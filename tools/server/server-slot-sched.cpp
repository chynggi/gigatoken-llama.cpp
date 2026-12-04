#include "server-slot-sched.h"

#include "common.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#ifdef _WIN32
#include <io.h>
#include <process.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

//
// server_prompt_cache
//

namespace {

static bool write_file_atomic(const std::string & final_path, const uint8_t * data, size_t size) {
    const std::string tmp_path = final_path + ".tmp";
#ifdef _WIN32
    FILE * f = std::fopen(tmp_path.c_str(), "wb");
#else
    const int fd = open(tmp_path.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW, 0600);
    FILE * f = fd >= 0 ? fdopen(fd, "wb") : nullptr;
    if (!f && fd >= 0) {
        close(fd);
        std::remove(tmp_path.c_str());
    }
#endif
    if (!f) {
        return false;
    }
    if (size > 0 && std::fwrite(data, 1, size, f) != size) {
        std::fclose(f);
        std::remove(tmp_path.c_str());
        return false;
    }
    if (std::fflush(f) != 0) {
        std::fclose(f);
        std::remove(tmp_path.c_str());
        return false;
    }
#ifdef _WIN32
    if (_commit(_fileno(f)) != 0) {
#else
    if (fsync(fileno(f)) != 0) {
#endif
        std::fclose(f);
        std::remove(tmp_path.c_str());
        return false;
    }
    if (std::fclose(f) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    if (std::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    return true;
}

static bool read_file_exact(const std::string & path, size_t expected_size, common_state_data & out) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        return false;
    }
    try {
        out.resize(expected_size);
    } catch (...) {
        std::fclose(f);
        return false;
    }
    const size_t n = expected_size > 0 ? std::fread(out.data(), 1, expected_size, f) : 0;
    std::fclose(f);
    if (n != expected_size) {
        out.clear();
        out.shrink_to_fit();
        return false;
    }
    return true;
}

} // namespace

server_prompt_cache::~server_prompt_cache() {
    for (auto & state : states) {
        remove_nvme_files(state);
    }
}

size_t server_prompt_cache::ram_size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.ram_size();
    }

    return res;
}

size_t server_prompt_cache::nvme_size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.nvme_size();
    }

    return res;
}

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

void server_prompt_cache::remove_nvme_files(server_prompt_cache_state & state) const {
    if (!state.nvme_path.empty()) {
        std::remove(state.nvme_path.c_str());
        state.nvme_path.clear();
        state.nvme_bytes = 0;
    }
    if (!state.nvme_drft_path.empty()) {
        std::remove(state.nvme_drft_path.c_str());
        state.nvme_drft_path.clear();
        state.nvme_drft_bytes = 0;
    }
}

void server_prompt_cache::erase_state(std::list<server_prompt_cache_state>::iterator it) {
    if (it == states.end()) {
        return;
    }
    remove_nvme_files(*it);
    states.erase(it);
}

bool server_prompt_cache::spill_to_nvme(server_prompt_cache_state & state) {
    if (state.is_on_nvme()) {
        return true;
    }
    if (cache_dir.empty()) {
        SRV_ERR("%s", "cannot spill prompt cache state to NVMe: cache_dir is empty\n");
        return false;
    }

    std::error_code ec;
    std::filesystem::create_directories(cache_dir, ec);
    if (ec) {
        SRV_ERR("failed to create NVMe prompt cache dir '%s': %s\n", cache_dir.c_str(), ec.message().c_str());
        return false;
    }

    const uint64_t id = next_nvme_id++;
#ifdef _WIN32
    const long pid = (long) _getpid();
#else
    const long pid = (long) getpid();
#endif
    const std::filesystem::path base = std::filesystem::path(cache_dir) /
        ("okv_state_" + std::to_string(pid) + "_" + std::to_string(id));
    const std::string main_path = base.string() + "_main.bin";
    const std::string drft_path = base.string() + "_drft.bin";

    const size_t main_bytes = state.data.main.size();
    const size_t drft_bytes = state.data.drft.size();

    if (!write_file_atomic(main_path, state.data.main.data(), main_bytes)) {
        SRV_ERR("failed to atomically write NVMe prompt cache state '%s'\n", main_path.c_str());
        return false;
    }
    if (drft_bytes > 0 && !write_file_atomic(drft_path, state.data.drft.data(), drft_bytes)) {
        SRV_ERR("failed to atomically write NVMe draft cache state '%s'\n", drft_path.c_str());
        std::remove(main_path.c_str());
        return false;
    }

    state.nvme_path       = main_path;
    state.nvme_bytes      = main_bytes;
    state.nvme_drft_path  = drft_bytes > 0 ? drft_path : "";
    state.nvme_drft_bytes = drft_bytes;

    state.data.main.clear();
    state.data.main.shrink_to_fit();
    state.data.drft.clear();
    state.data.drft.shrink_to_fit();

    SRV_TRC(" - spilled prompt state (%d tokens, %.3f MiB) to NVMe '%s'\n",
            state.prompt.n_tokens(), state.nvme_size() / (1024.0 * 1024.0), main_path.c_str());
    return true;
}

void server_prompt_cache::evict_oldest_nvme_to_fit(size_t extra_bytes) {
    if (nvme_limit_size == 0) {
        return;
    }
    while (nvme_size() + extra_bytes > nvme_limit_size) {
        auto it = states.begin();
        while (it != states.end() && !it->is_on_nvme()) {
            ++it;
        }
        if (it == states.end()) {
            break;
        }
        SRV_WRN(" - NVMe prompt cache limit reached, evicting oldest NVMe entry (size = %.3f MiB)\n",
                it->nvme_size() / (1024.0 * 1024.0));
        erase_state(it);
    }
}

void server_prompt_cache::spill_oldest_ram_to_fit(size_t extra_bytes, server_prompt_cache_state * skip_state) {
    if (limit_size == 0) {
        return;
    }
    while (ram_size() + extra_bytes > limit_size) {
        auto it = states.begin();
        while (it != states.end() && (it->is_on_nvme() || (&(*it) == skip_state))) {
            ++it;
        }
        if (it == states.end()) {
            break;
        }
        const size_t blob_bytes = it->data.size();
        if (nvme_limit_size > 0 && blob_bytes > nvme_limit_size) {
            SRV_WRN(" - RAM prompt cache limit reached and entry (%.3f MiB) exceeds NVMe limit, evicting\n",
                    blob_bytes / (1024.0 * 1024.0));
            erase_state(it);
            continue;
        }
        evict_oldest_nvme_to_fit(blob_bytes);
        if (!spill_to_nvme(*it)) {
            SRV_WRN(" - spill to NVMe failed, evicting oldest RAM entry (size = %.3f MiB)\n",
                    it->ram_size() / (1024.0 * 1024.0));
            erase_state(it);
        }
    }
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) {
    if (state_size_tgt == 0) {
        SRV_ERR("%s", "refusing to allocate 0-byte prompt cache entry\n");
        return nullptr;
    }

    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return nullptr;
        }
    }

    // calculate checkpoints size to see if it will fit with the prompt
    size_t checkpoints_size = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size += ckpt->size();
    }

    const size_t blob_bytes     = state_size_tgt + state_size_dft;
    const size_t state_size_new = blob_bytes + checkpoints_size;

    // skip over-limit entries to avoid disturbing the cache
    if (cache_mode == SERVER_PROMPT_CACHE_MODE_RAM) {
        if (limit_size > 0 && state_size_new > limit_size) {
            SRV_WRN(" - prompt state size %.3f MiB exceeds RAM cache size limit %.3f MiB, skipping\n",
                    state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
            return nullptr;
        }
    } else if (cache_mode == SERVER_PROMPT_CACHE_MODE_NVME) {
        if (nvme_limit_size > 0 && blob_bytes > nvme_limit_size) {
            SRV_WRN(" - prompt state size %.3f MiB exceeds NVMe cache size limit %.3f MiB, skipping\n",
                    blob_bytes / (1024.0 * 1024.0), nvme_limit_size / (1024.0 * 1024.0));
            return nullptr;
        }
    } else {
        // MIXED: entry must fit in either RAM budget or NVMe budget
        const bool exceeds_ram  = (limit_size > 0 && state_size_new > limit_size);
        const bool exceeds_nvme = (nvme_limit_size > 0 && blob_bytes > nvme_limit_size);
        if (exceeds_ram && exceeds_nvme) {
            SRV_WRN(" - prompt state size %.3f MiB exceeds both RAM (%.3f MiB) and NVMe (%.3f MiB) limits, skipping\n",
                    state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), nvme_limit_size / (1024.0 * 1024.0));
            return nullptr;
        }
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            auto to_erase = it++;
            erase_state(to_erase);
        } else {
            ++it;
        }
    }

    if (cache_mode == SERVER_PROMPT_CACHE_MODE_RAM) {
        if (limit_size > 0) {
            // make room before allocating the new vectors to avoid breaching the limit
            while (!states.empty() && ram_size() + state_size_new > limit_size) {
                SRV_WRN(" - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n",
                        states.front().size() / (1024.0 * 1024.0));

                erase_state(states.begin());
            }
        }
    } else if (cache_mode == SERVER_PROMPT_CACHE_MODE_NVME) {
        evict_oldest_nvme_to_fit(blob_bytes);
    } else {
        if (limit_size > 0 && state_size_new > limit_size) {
            evict_oldest_nvme_to_fit(blob_bytes);
        } else {
            spill_oldest_ram_to_fit(state_size_new);
        }
    }

    common_state_data state_data_tgt;
    common_state_data state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        if (cache_mode == SERVER_PROMPT_CACHE_MODE_RAM) {
            limit_size = std::max<size_t>(1, 0.4*ram_size());
            SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));
        }

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ {
            /*.tokens      =*/ prompt.tokens.clone(),
            /*.checkpoints =*/ prompt.checkpoints,
            /*.lora        =*/ prompt.lora,
        },
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
        /*.nvme_path       =*/ "",
        /*.nvme_bytes      =*/ 0,
        /*.nvme_drft_path  =*/ "",
        /*.nvme_drft_bytes =*/ 0,
    });

    return &states.back();
}

bool server_prompt_cache::commit_save(server_prompt_cache_state * state) {
    if (!state) {
        return false;
    }
    if (cache_mode == SERVER_PROMPT_CACHE_MODE_RAM) {
        return true;
    }

    auto find_state_iter = [&]() {
        for (auto it = states.begin(); it != states.end(); ++it) {
            if (&(*it) == state) {
                return it;
            }
        }
        return states.end();
    };

    if (cache_mode == SERVER_PROMPT_CACHE_MODE_NVME) {
        evict_oldest_nvme_to_fit(state->data.size());
        if (!spill_to_nvme(*state)) {
            erase_state(find_state_iter());
            return false;
        }
        evict_oldest_nvme_to_fit(0);
        return true;
    }

    // SERVER_PROMPT_CACHE_MODE_MIXED: keep hot entries in RAM up to limit_size; spill cold entries to NVMe
    if (limit_size > 0 && ram_size() > limit_size) {
        spill_oldest_ram_to_fit(0, state);
        if (ram_size() > limit_size) {
            // This single state exceeds RAM budget -> spill it directly to NVMe
            evict_oldest_nvme_to_fit(state->data.size());
            if (!spill_to_nvme(*state)) {
                erase_state(find_state_iter());
                return false;
            }
        }
    }
    evict_oldest_nvme_to_fit(0);
    return true;
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, float effort_alpha, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const {
    // a prompt made with another lora config or steering alpha is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || prompt.effort_alpha != effort_alpha || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size(); // empty slot: any cache entry wins
    float f_sim_best  = float(lcp) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (it->prompt.effort_alpha != effort_alpha) {
            SRV_TRC("   - prompt with length %7zu, skipping, other reasoning effort\n", it->prompt.tokens.size());
            continue;
        }
        if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
            continue;
        }

        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            it_best = it;
        }
    }

    if (it_best != states.cend()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);
    }

    return it_best;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, float effort_alpha, const std::vector<common_adapter_lora_info> & lora_new) const {
    int lcp = 0;

    return find_better(prompt, tokens_new, effort_alpha, lora_new, lcp) != states.cend();
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, float effort_alpha, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    int lcp_best = 0;

    const auto it_found = find_better(prompt, tokens_new, effort_alpha, lora_new, lcp_best);

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(it_found, it_found);

    if (it_best != states.end()) {
        const int64_t t_start = ggml_time_us();

        if (!it_best->is_on_nvme()) {
            {
                const auto & data = it_best->data.main;

                const size_t size = data.size();
                if (size == 0) {
                    SRV_ERR("%s", "evicting empty prompt cache state\n");
                    erase_state(it_best);
                    return false;
                }
                const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_ERR("failed to restore state with size %zu\n", size);

                    return false;
                }
            }

            {
                const auto & data = it_best->data.drft;

                if (!data.empty()) {
                    GGML_ASSERT(ctx_dft);

                    const size_t size = data.size();
                    const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                    if (n != size) {
                        SRV_WRN("failed to restore state with size %zu\n", size);

                        return false;
                    }
                }
            }
        } else {
            {
                common_state_data tmp_main;
                if (it_best->nvme_bytes == 0 || !read_file_exact(it_best->nvme_path, it_best->nvme_bytes, tmp_main) || tmp_main.empty()) {
                    SRV_ERR("failed to read NVMe prompt cache state '%s'\n", it_best->nvme_path.c_str());
                    erase_state(it_best);
                    return false;
                }

                const size_t size = tmp_main.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_tgt, tmp_main.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_ERR("failed to restore NVMe state with size %zu\n", size);
                    return false;
                }
            }

            if (!it_best->nvme_drft_path.empty()) {
                GGML_ASSERT(ctx_dft);

                common_state_data tmp_drft;
                if (it_best->nvme_drft_bytes == 0 || !read_file_exact(it_best->nvme_drft_path, it_best->nvme_drft_bytes, tmp_drft) || tmp_drft.empty()) {
                    SRV_ERR("failed to read NVMe draft prompt cache state '%s'\n", it_best->nvme_drft_path.c_str());
                    erase_state(it_best);
                    return false;
                }

                const size_t size = tmp_drft.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, tmp_drft.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_WRN("failed to restore NVMe draft state with size %zu\n", size);
                    return false;
                }
            }
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == (int) it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        prompt = std::move(it_best->prompt);

        erase_state(it_best);

        SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
    }

    return true;
}

void server_prompt_cache::update() {
    if (cache_mode == SERVER_PROMPT_CACHE_MODE_RAM) {
        if (limit_size > 0) {
            while (!states.empty() && ram_size() > limit_size) {
                SRV_WRN(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", states.front().size() / (1024.0 * 1024.0));

                erase_state(states.begin());
            }
        }
    } else if (cache_mode == SERVER_PROMPT_CACHE_MODE_NVME) {
        evict_oldest_nvme_to_fit(0);
    } else {
        spill_oldest_ram_to_fit(0);
        evict_oldest_nvme_to_fit(0);
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    size_t total_budget = 0;
    if (cache_mode == SERVER_PROMPT_CACHE_MODE_RAM) {
        total_budget = limit_size;
    } else if (cache_mode == SERVER_PROMPT_CACHE_MODE_NVME) {
        total_budget = nvme_limit_size;
    } else if (limit_size > 0 && nvme_limit_size > 0) {
        total_budget = limit_size + nvme_limit_size;
    } else {
        total_budget = std::max(limit_size, nvme_limit_size);
    }

    // dynamically increase the token limit if it can fit in the memory/storage limit
    const size_t limit_tokens_cur = total_budget > 0 ? std::max<size_t>(limit_tokens, total_budget/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, states.front().size() / (1024.0 * 1024.0));

            erase_state(states.begin());
        }
    }

    SRV_TRC(" - cache state: %zu prompts, RAM %.3f MiB / NVMe %.3f MiB (limits: RAM %.3f MiB, NVMe %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), ram_size() / (1024.0 * 1024.0), nvme_size() / (1024.0 * 1024.0),
            limit_size / (1024.0 * 1024.0), nvme_limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p [%s]: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.is_on_nvme() ? "NVMe" : "RAM",
                state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < 0.5f) {
                update_cache = true;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (prompt_cache == nullptr || task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, task.params.effort_alpha, lora);

    return { ret->id, update_cache };
}
