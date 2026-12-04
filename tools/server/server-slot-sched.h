#pragma once

#include "server-common.h"
#include "server-task.h"

#include <cstdint>
#include <list>
#include <memory>
#include <string>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    // reasoning effort steering alpha the state was computed with; a state is reused only at the same alpha
    float effort_alpha = 0.0f;

    void clear() {
        tokens.clear();
        checkpoints.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
            effort_alpha,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;
};

struct server_prompt_data {
    common_state_data main;
    common_state_data drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

enum server_prompt_cache_mode {
    SERVER_PROMPT_CACHE_MODE_RAM   = 0,
    SERVER_PROMPT_CACHE_MODE_NVME  = 1,
    SERVER_PROMPT_CACHE_MODE_MIXED = 2,
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    // Optional NVMe disk backing (used in NVME and MIXED modes)
    std::string nvme_path;
    size_t      nvme_bytes = 0;
    std::string nvme_drft_path;
    size_t      nvme_drft_bytes = 0;

    bool is_on_nvme() const {
        return !nvme_path.empty();
    }

    size_t ram_size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }

    size_t nvme_size() const {
        return nvme_bytes + nvme_drft_bytes;
    }

    size_t size() const {
        return ram_size() + nvme_size();
    }
};

struct server_prompt_cache {
    server_prompt_cache(
            int32_t limit_size_mib,
            size_t limit_tokens,
            server_prompt_cache_mode cache_mode = SERVER_PROMPT_CACHE_MODE_RAM,
            const std::string & cache_dir = "",
            int32_t nvme_limit_mib = 0) {
        this->limit_size       = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens     = limit_tokens;
        this->cache_mode       = cache_mode;
        this->cache_dir        = cache_dir;
        this->nvme_limit_size  = 1024ull*1024ull*(nvme_limit_mib < 0 ? 0 : nvme_limit_mib);
    }

    ~server_prompt_cache();

    std::list<server_prompt_cache_state> states;

    // tiering config
    server_prompt_cache_mode cache_mode = SERVER_PROMPT_CACHE_MODE_RAM;
    std::string cache_dir;
    uint64_t next_nvme_id = 1;

    // in bytes, 0 = no limit (RAM budget in RAM/MIXED modes)
    size_t limit_size = 0;

    // in bytes, 0 = no limit (NVMe budget in NVME/MIXED modes)
    size_t nvme_limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    size_t ram_size() const;

    size_t nvme_size() const;

    size_t size() const;

    size_t n_tokens() const;

    void remove_nvme_files(server_prompt_cache_state & state) const;

    void erase_state(std::list<server_prompt_cache_state>::iterator it);

    bool spill_to_nvme(server_prompt_cache_state & state);

    void evict_oldest_nvme_to_fit(size_t extra_bytes);

    void spill_oldest_ram_to_fit(size_t extra_bytes, server_prompt_cache_state * skip_state = nullptr);

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    // finalize tier placement (RAM / NVMe spill / eviction) right after state_seq_get_data_ext succeeds
    bool commit_save(server_prompt_cache_state * state);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, float effort_alpha, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const;

    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, float effort_alpha, const std::vector<common_adapter_lora_info> & lora_new) const;

    // restore the result of find_better into the slot `id_slot`
    bool load(server_prompt & prompt, const server_tokens & tokens_new, float effort_alpha, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot);

    void update();
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // only for logging

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;
};
