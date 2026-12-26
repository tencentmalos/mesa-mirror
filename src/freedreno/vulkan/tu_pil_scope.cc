/* SPDX-License-Identifier: MIT
 * RenderDoc PIL diagnostics on Adreno 830 and 840. Keep KGSL leases, command recordings
 * and queue executions device-local. Calibration markers carry no metric data.
 */
#include "tu_pil_scope.h"
#include "tu_buffer.h"
#include "tu_cmd_buffer.h"
#include "tu_cs.h"
#include "tu_device.h"
#include "tu_image.h"
#include "tu_queue.h"
#include "vk_format.h"
#include "vk_command_pool.h"
#include "vk_fence.h"
#include <atomic>
#include <mutex>
#include <new>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include "util/os_misc.h"

enum : uint32_t { success = 0, unavailable = 4, invalid = 5 };
enum class scope_kind { command, queue };
enum : uint32_t {
   a830_sample = 1u << 28, a830_marker = 3u << 28,
   a830_drain = 6u << 28, a830_save_cursor = 8u << 28,
};
static constexpr uint32_t context_header = 256;
/* LOPC records carry an 8-bit stream id, which limits distinct counters.
 * Lanes can repeat a counter: PIL 2026.8 adds one CP ALWAYS_COUNT and
 * always-on clock lane pair to every trace it starts and never drops the
 * earlier ones, so one RenderDoc replay process with a trace per metric
 * passes 97 lanes after 47 traces. Duplicates share a counter. */
static constexpr unsigned max_counters = 256;
static constexpr unsigned max_lanes = 1024;
/* DBGC configuration registers 0x700..0x7df. */
static constexpr unsigned config_regs = 0xe0;
/* Some BR blocks have KGSL perf-RAM slots but no DBGC low-overhead route.
 * Take the same 64-bit snapshots as Vulkan performance queries, at isolated
 * draw boundaries. The SDK still evaluates each metric from its own lanes. */
static constexpr unsigned max_raw_lanes = 8;
/* BR has 14 CP, 4 TSE and 24 SP slots. The two SP trigger routes alias. */
static constexpr unsigned max_dispatch_lanes = 14 + 4 + 24;
static constexpr unsigned raw_ordinals = 4096;
static constexpr unsigned raw_rows = 8 * raw_ordinals;
static constexpr uint32_t raw_tile_token = 0x50494c54;
struct tu_pil_raw_capture {
   unsigned count;
   uint16_t regs[max_raw_lanes];
   uint8_t streams[max_raw_lanes];
   unsigned dispatch_count;
   uint16_t dispatch_regs[max_dispatch_lanes];
   uint8_t dispatch_streams[max_dispatch_lanes];
   unsigned offset;
   unsigned next_tile_row;
   bool overflow;
   bool active() const { return count || dispatch_count; }
   unsigned stride() const { return 8 * (count + dispatch_count + 1); }
};
struct tu_pil_draw_slots {
   VkBuffer buffer;
   VkDeviceSize offset;
   uint32_t count;
   uint32_t ordinal;
   bool failed;
   uint64_t cursor_iova;
};
struct queue_capture;
struct scope_binding {
   tu_pil_raw_capture raw;
   queue_capture *queue_capture_state;
   scope_kind kind;
   const void *target;
   tu_scope_monitor *monitor;
   VkFence completion;
   scope_binding *next;
   tu_pil_draw_slots draws;
   tu_bo *source;
   uint64_t source_iova;
   size_t size;
   /* Context-save words follow the two record rings. */
   size_t saved;
   uint32_t lane_count;
   tu_pil_lane_descriptor lanes[max_lanes];
   uint32_t config[config_regs];
   uint32_t batch;
   bool unsampled_bv;
   /* Executions report nothing: the lane set has counters without a route
    * (or sampled too late), or samples SP counters at two points. */
   bool unrouted;
   /* Lane generation the recording was set up for, see tu_pil_state. */
   uint32_t generation;
   /* Draws and dispatches sampled in the recording, set at its end. */
   uint32_t rows;
   tu_lopc_layout layout;
   bool recorded, ending, writable, writer_armed;
   unsigned preparing;
   tu_queue *last_queue;
   uint32_t last_timestamp;
};

enum : uint8_t { pipe_br = 0, pipe_bv = 1 };

/* The scope writer programs the DBGC directly. Select only the chip IDs
 * with the A830/A840 LOPC register and record layout. */
static bool
has_pil_scope_layout(const tu_device *dev)
{
   switch (dev->physical_device->dev_id.chip_id) {
   case 0x44050000: /* A830 */
   case 0x44050001: /* A830, revision 1 */
   case 0x44050a31: /* A840, three slices */
   case 0x44050a21: /* A840, two slices */
      return true;
   default:
      return false;
   }
}

/* How the A830 DBGC samples one KGSL counter block in low-overhead mode.
 * A counter register has a fixed LOPC stream id; on BR it is the index of
 * the 64-bit register in the RBBM_PERFCTR file, (offset - 0x1b0) / 2. The
 * DBGC writes a record for it at each sample when the trigger of the cluster
 * that owns its select bit is set; a draw's value is the difference between
 * the samples around it, so the cluster decides which part of the draw the
 * counter covers. Only routes observed on Odin3 are listed; lanes in other
 * blocks can use register snapshots if their counter bank is known.
 *
 * The SP counters can be sampled in SP_VS or SP_PS. Vertex-stage countables
 * use SP_VS; everything else uses SP_PS, the last stage of a draw, so that
 * fragment and whole-draw counters are not attributed to a later draw.
 *
 * The GRAS trigger samples the TSE back end correctly. Its front-end
 * countables have advanced into the next draws by the time it fires (GoW4:
 * FE_INPUT_PRIM gives 160 and 0 for two consecutive 80-triangle draws, and
 * 17% of the frame's primitives move between draws from run to run while
 * BE_OUTPUT_VISIBLE_PRIM is stable). These countables require isolated draws. */
enum a830_countables : uint8_t {
   countables_all,
   countables_vs,
   countables_not_vs,
   countables_tse_be,
};
struct a830_route {
   uint32_t group;        /* KGSL perfcounter group */
   uint16_t first, slots; /* counter register of slot 0, number of slots */
   uint16_t stream;       /* stream id of slot 0 */
   uint8_t pipe;
   uint16_t trigger;      /* cluster trigger register */
   uint16_t select;       /* select word holding slot 0 */
   uint8_t bit;           /* select bit of slot 0 */
   uint8_t countables;    /* a830_countables */
};
static const a830_route a830_routes[] = {
   {0,  0x1b0, 14, 0,   pipe_br, 0x701, 0x710, 0, countables_all},     /* CP, FE_US */
   {6,  0x216, 4,  51,  pipe_br, 0x7a4, 0x7b7, 0, countables_tse_be},  /* TSE, GRAS */
   {10, 0x26e, 24, 95,  pipe_br, 0x7a2, 0x7b1, 0, countables_vs},      /* SP, SP_VS */
   {10, 0x26e, 24, 95,  pipe_br, 0x7a5, 0x7ba, 0, countables_not_vs},  /* SP, SP_PS */
   {49, 0x2fc, 12, 171, pipe_bv, 0x7a9, 0x7c9, 0, countables_all},     /* BV_SP, BV SP_VS */
};

/* A8XX SP countables that count vertex-stage work only. */
static bool
sp_vertex_countable(uint32_t selector)
{
   switch (selector) {
   case 12: /* VS_STAGE_WAVE_CYCLES */
   case 13: /* VS_STAGE_WAVE_SAMPLES */
   case 15: /* VS_STAGE_DURATION_CYCLES */
   case 33: /* VS_STAGE_TEX_INSTRUCTIONS */
   case 34: /* VS_STAGE_EFU_INSTRUCTIONS */
   case 35: /* VS_STAGE_FULL_ALU_INSTRUCTIONS */
   case 36: /* VS_STAGE_HALF_ALU_INSTRUCTIONS */
   case 43: /* VS_INSTRUCTIONS */
   case 60: /* VS_STAGE_HALF_EFU_INSTRUCTIONS */
   case 75: /* WORKING_EU_VS_STAGE */
   case 76: /* ANY_EU_WORKING_VS_STAGE */
      return true;
   default:
      return false;
   }
}
/* A8XX TSE countables of the back end: BE_* (1-33, 61). */
static bool
tse_back_end_countable(uint32_t selector)
{
   return selector <= 33 || selector == 61;
}
static constexpr uint32_t group_alwayson = 27;
static constexpr uint32_t group_sp = 10;
static constexpr uint16_t trigger_sp_vs = 0x7a2, trigger_sp_ps = 0x7a5;
/* KGSL BV_CP (44) .. BV_RB (56). */
static bool
bv_group(uint32_t group)
{
   return group >= 44 && group <= 56;
}
/* Stream ids for BV counters without a route. No record carries them: they
 * are above every BR stream id and the BV_SP range. */
static constexpr uint32_t unsampled_bv_stream = 200;
/* Shared stream id of counters without a route. No record carries it. */
static constexpr uint32_t unrouted_stream = 254;

/* Validate the KGSL lease against the A8XX register banks (a6xx.xml).
 * GBIF has its own register file; give its eight slots distinct IDs in
 * the unused range between native BV_SP and the unsampled BV descriptors. */
static int
register_sample_stream(uint32_t group, uint32_t offset)
{
   static constexpr struct {
      uint16_t group, first, slots, stream;
   } banks[] = {
      {1,  0x1cc,  4,  14}, /* RBBM */
      {2,  0x1d4,  8,  18}, /* PC */
      {8,  0x226, 24,  59}, /* UCHE */
      {9,  0x256, 12,  83}, /* TP */
      {26, 0x2ba,  4, 133}, /* CMP */
      {13, 0x3cc6, 8, 192}, /* GBIF */
   };
   for (const auto &bank : banks) {
      if (group == bank.group && offset >= bank.first && offset < bank.first + 2u * bank.slots &&
          !(offset & 1))
         return bank.stream + (offset - bank.first) / 2;
   }
   return -1;
}

struct pil_counter {
   uint32_t group, selector, stream;
   uint16_t trigger, select;
   uint8_t pipe, bit;
   bool leased;
   /* A BV counter that is leased but not sampled. Data is valid only while
    * the BV pipe stays idle, which it does without concurrent binning. */
   bool unsampled;
   /* A counter without an A830 low-overhead route: leased, never sampled. */
   bool unrouted;
};
struct tu_pil_state {
   std::mutex lock;
   bool enabled = false;
   bool sdk = false;
   uint32_t mode = 0;
   bool dispatch_client = false;
   unsigned recordings = 0;
   /* Bumped when a new lane set replaces one that finished recordings still
    * reference. Those recordings then report nothing. */
   uint32_t generation = 0;
   /* Requested lanes in order; duplicates share a counter. */
   unsigned count = 0;
   uint32_t groups[max_lanes], selectors[max_lanes];
   uint16_t lane_counter[max_lanes];
   unsigned counter_count = 0;
   pil_counter counters[max_counters];
   /* Why the current lane set reports nothing, or TU_PIL_LANES_ACCEPTED. */
   uint32_t refusal = TU_PIL_LANES_ACCEPTED, refused_group = 0, refused_selector = 0;
   /* SP counters are sampled both in SP_VS and SP_PS: drop every execution. */
   bool mixed_sample_points = false;
   bool serialize_draws = false;
   tu_pil_raw_capture raw = {};
   /* Largest BR records per sample seen in a result of the current lane set. */
   std::atomic<uint32_t> measured_records_per_sample{0};
   scope_binding *bindings = nullptr;
   tu_pil_lane_status status = {1};
};

void
tu_pil_init(tu_device *dev)
{
   dev->pil_scope = new (std::nothrow) tu_pil_state();
   if (TU_DEBUG(PIL_NO_BV_SURFACES))
      mesa_logi("PIL: surfaces are described on BR only "
                "(TU_DEBUG=pilnobvsurfaces)");
   if (TU_DEBUG(PIL_TS_LAST_BIN))
      mesa_logi("PIL: timestamps in GMEM render passes keep the last bin's "
                "value (TU_DEBUG=piltslastbin)");
   if (TU_DEBUG(PIL_NESTED_LOADS))
      mesa_logi("PIL: GMEM loads are recorded inside the Render stage of each "
                "bin (TU_DEBUG=pilnestedloads)");
}

/* Keep outstanding references on a failed PUT, so that disable can retry. */
static bool
release_leases(tu_device *dev)
{
   auto *state = dev->pil_scope;
   bool released = true;
   for (int i = state->counter_count - 1; i >= 0; i--) {
      auto &c = state->counters[i];
      if (!c.leased)
         continue;
      if (!dev->instance->knl->pil_counter_lease(dev, c.group, c.selector, nullptr))
         c.leased = false;
      else
         released = false;
   }
   if (released)
      state->counter_count = 0;
   return released;
}

enum route_result { route_none, route_ok, route_late };

/* Map a leased counter register to its A830 low-overhead route. */
static route_result
route_counter(uint32_t group, uint32_t selector, uint32_t offset, pil_counter *c)
{
   c->trigger = c->select = 0;
   c->bit = 0;
   c->pipe = pipe_br;
   if (group == group_alwayson) {
      /* The clock is carried by the timestamp records, not by a select bit.
       * Its descriptor is zero outside the always-on register range. */
      if (offset != 974 && offset != 2279)
         return route_none;
      c->stream = offset == 974 ? 155u : 0u;
      return route_ok;
   }
   for (const auto &r : a830_routes) {
      if (r.group != group || offset < r.first || offset >= r.first + 2u * r.slots ||
          ((offset - r.first) & 1))
         continue;
      if ((r.countables == countables_vs && !sp_vertex_countable(selector)) ||
          (r.countables == countables_not_vs && sp_vertex_countable(selector)))
         continue;
      const unsigned slot = (offset - r.first) / 2;
      c->stream = r.stream + slot;
      c->pipe = r.pipe;
      c->trigger = r.trigger;
      c->select = r.select + (r.bit + slot) / 32;
      c->bit = (r.bit + slot) % 32;
      return r.countables == countables_tse_be && !tse_back_end_countable(selector)
                ? route_late : route_ok;
   }
   return route_none;
}

/* The BV pipe runs only the binning pass of concurrent binning. A BV counter
 * without a route is leased so that the request is honoured, but nothing
 * samples it; an execution in which BV ran is then dropped. */
static bool
unsampled_bv_counter(const tu_pil_state *state, pil_counter *c)
{
   if (!bv_group(c->group))
      return false;
   unsigned used = 0;
   for (unsigned i = 0; i < state->counter_count; i++)
      used += state->counters[i].unsampled;
   if (unsampled_bv_stream + used >= unrouted_stream)
      return false;
   c->stream = unsampled_bv_stream + used;
   c->pipe = pipe_bv;
   c->trigger = c->select = 0;
   c->unsampled = true;
   return true;
}

static bool
same_request(const tu_pil_state *state, bool sdk, uint32_t mode, uint32_t count, const uint32_t *groups,
             const uint32_t *ids)
{
   return state->sdk == sdk && state->mode == mode && state->count == count &&
          !memcmp(state->groups, groups, count * sizeof(groups[0])) &&
          !memcmp(state->selectors, ids, count * sizeof(ids[0]));
}

static uint32_t enable_lanes_locked(tu_device *dev, uint32_t mode, uint32_t count,
                                    const uint32_t *groups, const uint32_t *ids, bool sdk);

static bool
serial_pil_counters(const tu_device *dev)
{
   return !dev->instance->drirc.perf.allow_concurrent_binning && !TU_DEBUG(PIL_NATIVE_COUNTERS);
}

static uint32_t VKAPI_CALL
enable_lanes(VkDevice device, uint32_t mode, uint32_t count, const uint32_t *groups,
             const uint32_t *ids, bool sdk)
{
   VK_FROM_HANDLE(tu_device, dev, device);
   if (!dev || !dev->pil_scope)
      return dev ? unavailable : invalid;
   auto *state = dev->pil_scope;
   std::lock_guard<std::mutex> guard(state->lock);
   auto &status = state->status;
   status = {1, status.requests + 1, TU_PIL_LANES_ACCEPTED, mode, count};
   status.flags = TU_PIL_LANE_STATUS_DISPATCH_ROWS | TU_PIL_LANE_STATUS_TRANSFER_STAGES;
   const uint32_t rc = enable_lanes_locked(dev, mode, count, groups, ids, sdk);
   if (rc == success && status.reason == TU_PIL_LANES_ACCEPTED && sdk && mode == 5 &&
       state->dispatch_client && serial_pil_counters(dev))
      status.flags |= TU_PIL_LANE_STATUS_ISOLATED_DISPATCH;
   status.counters = state->counter_count;
   if (rc != success && status.reason == TU_PIL_LANES_ACCEPTED)
      status.reason = TU_PIL_LANES_UNSUPPORTED_MODE;
   return rc;
}

VkResult VKAPI_CALL
tu_pil_enable_dispatch_counters(VkDevice device)
{
   VK_FROM_HANDLE(tu_device, dev, device);
   if (!dev || !dev->pil_scope || !has_pil_scope_layout(dev))
      return VK_ERROR_FEATURE_NOT_PRESENT;
   auto *state = dev->pil_scope;
   std::lock_guard<std::mutex> guard(state->lock);
   // Older consumers reject labelled rows from compute-only command buffers.
   // Keep their existing rows until a consumer opts in before a trace.
   if (!state->dispatch_client && state->enabled)
      return VK_NOT_READY;
   state->dispatch_client = true;
   return VK_SUCCESS;
}

VkResult VKAPI_CALL
tu_pil_get_lane_status(VkDevice device, tu_pil_lane_status *out)
{
   VK_FROM_HANDLE(tu_device, dev, device);
   if (!dev || !dev->pil_scope || !out)
      return VK_ERROR_INITIALIZATION_FAILED;
   std::lock_guard<std::mutex> guard(dev->pil_scope->lock);
   *out = dev->pil_scope->status;
   return VK_SUCCESS;
}

static uint32_t
enable_lanes_locked(tu_device *dev, uint32_t mode, uint32_t count, const uint32_t *groups,
                    const uint32_t *ids, bool sdk)
{
   auto *state = dev->pil_scope;
   auto &status = state->status;
   if (!groups || !ids || !count)
      return invalid;
   if (sdk && (!has_pil_scope_layout(dev) || !dev->physical_device->has_preemption))
      return unavailable;
   if (count > max_lanes) {
      status.reason = TU_PIL_LANES_TOO_MANY;
      return unavailable;
   }
   if (mode != 5 && !(sdk && mode == 1))
      return unavailable;
   /* The SDK may repeat the stage trace's clock lanes after earlier traces.
    * Keep all requested descriptors in order; duplicate lanes share a lease. */
   if (mode == 1) {
      bool cp = false, clock = false;
      for (uint32_t i = 0; i < count; i++) {
         if (groups[i] == 0 && ids[i] == 1)
            cp = true;
         else if (groups[i] == group_alwayson && ids[i] == 0)
            clock = true;
         else
            return unavailable;
      }
      if (!cp || !clock)
         return unavailable;
   }

   if (state->enabled || state->recordings) {
      if (same_request(state, sdk, mode, count, groups, ids)) {
         state->enabled = true;
         status.reason = state->refusal;
         status.group = state->refused_group;
         status.selector = state->refused_selector;
         return success;
      }
      /* A trace with another lane set is still running. */
      if (state->enabled) {
         status.reason = TU_PIL_LANES_BUSY;
         mesa_logw("PIL: a different set of %u lanes is requested while the current %u are traced",
                   count, state->count);
         return unavailable;
      }
      /* The previous trace ended, but command buffers recorded during it are
       * not reset yet. They stay valid; their scopes were set up for the old
       * lanes, so from now on their executions report nothing. */
      mesa_logi("PIL: %u recordings of the previous %u lanes will report no results", state->recordings,
                state->count);
      state->generation++;
   }
   if (!release_leases(dev))
      return unavailable;
   unsigned unrouted = 0;
   const bool serial_draws = sdk && mode == 5 && serial_pil_counters(dev);
   state->serialize_draws = false;
   state->raw = {};
   for (uint32_t i = 0; i < count; i++) {
      unsigned j = 0;
      while (j < state->counter_count &&
             (state->counters[j].group != groups[i] || state->counters[j].selector != ids[i]))
         j++;
      if (j == state->counter_count) {
         if (state->counter_count == max_counters) {
            status.reason = TU_PIL_LANES_TOO_MANY;
            status.group = groups[i];
            status.selector = ids[i];
            return unavailable;
         }
         auto &c = state->counters[state->counter_count];
         c = {groups[i], ids[i]};
         uint32_t offset = 0;
         int err = dev->instance->knl->pil_counter_lease(dev, groups[i], ids[i], &offset);
         if (err) {
            /* As for a lane without a route: accept the request, sample
             * nothing, drop every execution and report it in the status. */
            mesa_logw("PIL lane %u:%u: no free KGSL counter (%d)", groups[i], ids[i], err);
            c.stream = unrouted_stream;
            c.pipe = pipe_br;
            c.trigger = c.select = 0;
            c.unrouted = true;
            state->counter_count++;
            if (!unrouted++) {
               status.reason = TU_PIL_LANES_NO_COUNTER;
               status.group = groups[i];
               status.selector = ids[i];
            }
            state->lane_counter[i] = j;
            continue;
         }
         c.leased = true;
         state->counter_count++;
         const route_result route = route_counter(groups[i], ids[i], offset, &c);
         if (serial_draws && state->dispatch_client && route != route_none && c.pipe == pipe_br &&
             c.trigger && !(c.group == 0 && c.selector == 1)) {
            /* The BR graphics triggers latch asynchronously even after a compute
             * WFI. Keep their normal graphics records; substitute the exact
             * leased register values only on verified dispatch endpoints. */
            auto &raw = state->raw;
            assert(raw.dispatch_count < max_dispatch_lanes);
            raw.dispatch_regs[raw.dispatch_count] = offset;
            raw.dispatch_streams[raw.dispatch_count++] = c.stream;
         }
         const int stream = register_sample_stream(c.group, offset);
         if (serial_draws && route == route_none && stream >= 0 &&
             state->raw.count < max_raw_lanes) {
            const unsigned raw = state->raw.count++;
            c.stream = stream;
            state->raw.regs[raw] = offset;
            state->raw.streams[raw] = c.stream;
            state->serialize_draws = true;
         } else if (route == route_late && serial_draws) {
            state->serialize_draws = true;
         } else if (route != route_ok && !unsampled_bv_counter(state, &c)) {
            /* Refusing the request here leaves the profiling layer unable to
             * trace again after a few refusals. Accept it, sample nothing for
             * this counter, drop every execution, and name the first such
             * lane in the status so that the consumer splits its request. */
            c.stream = unrouted_stream;
            c.pipe = pipe_br;
            c.trigger = c.select = 0;
            c.unrouted = true;
            if (!unrouted++) {
               status.reason = route == route_late ? TU_PIL_LANES_LATE_SAMPLE : TU_PIL_LANES_NO_ROUTE;
               status.group = groups[i];
               status.selector = ids[i];
            }
            if (route == route_late)
               mesa_logw("PIL lane %u:%u: TSE front-end counter, sampled after later draws reach it",
                         groups[i], ids[i]);
            else
               mesa_logw("PIL lane %u:%u: counter register %#x has no A830 low-overhead route",
                         groups[i], ids[i], offset);
         }
      }
      state->lane_counter[i] = j;
   }
   /* A per-draw SP_VS difference and an SP_PS difference cover different
    * intervals; a metric that relates them is wrong for small draws (GoW4:
    * "% Shader ALU Capacity Utilized" up to 8781%). */
   const pil_counter *vs = nullptr;
   bool ps = false;
   for (unsigned i = 0; i < state->counter_count; i++) {
      const auto &c = state->counters[i];
      if (c.group != group_sp || c.unrouted)
         continue;
      if (c.trigger == trigger_sp_vs && !vs)
         vs = &c;
      ps |= c.trigger == trigger_sp_ps;
   }
   state->mixed_sample_points = vs && ps && !serial_draws;
   if (vs && ps && serial_draws) {
      /* Sample the complete BR SP lane set at fragment completion. WFI at
       * each draw boundary keeps a later draw's vertex work out of the delta. */
      for (unsigned i = 0; i < state->counter_count; i++) {
         auto &c = state->counters[i];
         if (c.group == group_sp && c.trigger == trigger_sp_vs) {
            c.trigger = trigger_sp_ps;
            c.select += 0x7ba - 0x7b1;
         }
      }
      state->serialize_draws = true;
   }
   if (state->mixed_sample_points) {
      if (!unrouted) {
         status.reason = TU_PIL_LANES_MIXED_SAMPLE_POINTS;
         status.group = vs->group;
         status.selector = vs->selector;
      }
      mesa_logw("PIL: SP lanes are sampled at both SP_VS and SP_PS (first vertex-stage lane %u:%u); "
                "executions report nothing", vs->group, vs->selector);
   }
   state->refusal = status.reason;
   state->refused_group = status.group;
   state->refused_selector = status.selector;
   state->measured_records_per_sample = 0;
   memcpy(state->groups, groups, count * sizeof(groups[0]));
   memcpy(state->selectors, ids, count * sizeof(ids[0]));
   state->count = count;
   state->enabled = true;
   state->sdk = sdk;
   state->mode = mode;
   if (!unrouted && state->serialize_draws)
      mesa_logi_once("PIL: isolating draws for additional A8XX counters "
                     "(TU_DEBUG=pilnativecounters restores native routes only)");
   unsigned unsampled = 0;
   for (unsigned i = 0; i < state->counter_count; i++)
      unsampled += state->counters[i].unsampled;
   mesa_logi("Turnip PIL enabled mode %u with %u lanes on %u counters (%u BV counters unsampled, "
             "%u without route, %u register snapshots)", mode, count, state->counter_count,
             unsampled, unrouted, state->raw.count);
   return success;
}

/* DBGC trigger and select register values for the leased counters. */
static void
scope_config(const tu_pil_state *state, uint32_t *config)
{
   memset(config, 0, config_regs * sizeof(config[0]));
   for (unsigned i = 0; i < state->counter_count; i++) {
      const auto &c = state->counters[i];
      if (!c.select)
         continue;
      config[c.trigger - 0x700] = 1;
      config[c.select - 0x700] |= 1u << c.bit;
   }
}

/* Lane descriptors in request order. */
static uint32_t
state_lanes(const tu_pil_state *state, tu_pil_lane_descriptor *lanes)
{
   for (unsigned i = 0; i < state->count; i++)
      lanes[i] = {state->groups[i], state->selectors[i],
                  state->counters[state->lane_counter[i]].stream};
   return state->count;
}

template <bool sdk>
static uint32_t VKAPI_CALL
enable(VkDevice device, uint32_t mode, uint32_t count, const uint32_t *groups, const uint32_t *ids)
{
   return enable_lanes(device, mode, count, groups, ids, sdk);
}

/* PI 92 supplies the options separately. A830 emits v33 records for the
 * public stage trace and low-overhead draw trace. */
template <bool sdk>
static uint32_t VKAPI_CALL
reserve_lopc_lanes(VkDevice device, uint32_t mode, uint32_t count, const uint32_t *groups,
                   const uint32_t *ids, uint32_t flags)
{
   if (sdk) {
      mesa_logi("PIL SDK enable mode=%u count=%u options=%#x", mode, count, flags);
      if (groups && ids)
         for (unsigned i = 0; i < MIN2(count, max_lanes); ++i)
            mesa_logi("PIL SDK lane %u/%u %u:%u", i, count, groups[i], ids[i]);
   }
   if (!(sdk && mode == 1 && flags == 0x3) && (mode != 5 || (flags & ~0x2u) != 0xd5u))
      return unavailable;
   return enable<sdk>(device, mode, count, groups, ids);
}

static void discard_queue_capture(scope_binding *item);

static void
erase(tu_device *dev, scope_binding **link)
{
   auto *item = *link;
   *link = item->next;
   if (item->queue_capture_state)
      discard_queue_capture(item);
   if (item->kind == scope_kind::command && item->draws.buffer) {
      auto *cmd = (tu_cmd_buffer *)item->target;
      cmd->pil_draw_slots = nullptr;
   }
   if (item->completion)
      dev->vk.dispatch_table.DestroyFence(tu_device_to_handle(dev), item->completion, nullptr);
   if (item->source)
      tu_bo_finish(dev, item->source);
   delete item;
}

/* A deferred fence belongs solely to this scope. It never borrows an
 * application's fence past the end-queue call. */
static VkResult
completed(tu_device *dev, scope_binding *item)
{
   if (item->last_queue)
      return tu_queue_wait_fence(item->last_queue, item->last_timestamp, 0);
   if (!item->completion)
      return VK_NOT_READY;
   return dev->vk.dispatch_table.GetFenceStatus(tu_device_to_handle(dev), item->completion);
}

static VkResult
counter_layout(VkDevice handle, uint32_t *count, tu_pil_lane_descriptor *lanes)
{
   VK_FROM_HANDLE(tu_device, dev, handle);
   if (!dev || !dev->pil_scope || !count)
      return VK_ERROR_INITIALIZATION_FAILED;
   auto *state = dev->pil_scope;
   std::lock_guard<std::mutex> guard(state->lock);
   const uint32_t capacity = lanes ? *count : 0;
   *count = 0;
   if (!state->enabled)
      return VK_NOT_READY;

   const uint32_t total = state->count;
   *count = lanes ? MIN2(capacity, total) : total;
   if (lanes) {
      tu_pil_lane_descriptor all[max_lanes];
      state_lanes(state, all);
      memcpy(lanes, all, *count * sizeof(lanes[0]));
      if (*count < total)
         return VK_INCOMPLETE;
   }
   return VK_SUCCESS;
}

static uint32_t VKAPI_CALL
disable(VkDevice device)
{
   VK_FROM_HANDLE(tu_device, dev, device);
   if (!dev || !dev->pil_scope)
      return invalid;
   auto *state = dev->pil_scope;
   std::lock_guard<std::mutex> guard(state->lock);
   for (auto *item = state->bindings; item; item = item->next) {
      if (item->preparing)
         return unavailable;
      if (item->recorded && !item->last_queue)
         continue;
      VkResult rc = completed(dev, item);
      if (rc != VK_SUCCESS && rc != VK_ERROR_DEVICE_LOST)
         return unavailable;
   }
   while (state->bindings)
      erase(dev, &state->bindings);
   state->enabled = false;
   // Recorded command buffers own their scratch BO and reference the actual
   // KGSL slots. They can be submitted again after PIL stops. Keep the same
   // leases until reset so the recorded commands cannot select recycled slots.
   if (state->recordings)
      return success;
   return release_leases(dev) ? success : unavailable;
}

tu_scope_submission *
tu_pil_prepare_lopc(VkDevice device, tu_scope_monitor *monitor, const tu_scope_storage *storage,
                    const tu_lopc_layout *streams)
{
   if (!streams || streams->lanes || streams->lane_count || !tu_scope_monitor_uses_device(monitor, device))
      return nullptr;
   tu_pil_lane_descriptor lanes[max_lanes];
   uint32_t count = ARRAY_SIZE(lanes);
   if (counter_layout(device, &count, lanes) != VK_SUCCESS)
      return nullptr;
   tu_lopc_layout layout = *streams;
   layout.lanes = lanes;
   layout.lane_count = count;
   return tu_scope_prepare_lopc(monitor, storage, &layout);
}

void
tu_pil_finish(tu_device *dev)
{
   auto *state = dev->pil_scope;
   if (!state)
      return;
   while (state->bindings) {
      auto *item = state->bindings;
      if (item->completion)
         dev->vk.dispatch_table.WaitForFences(tu_device_to_handle(dev), 1, &item->completion,
                                             VK_TRUE, UINT64_MAX);
      erase(dev, &state->bindings);
   }
   if (!release_leases(dev))
      mesa_logw("Turnip PIL: KGSL counter release failed during device teardown");
   delete state;
   dev->pil_scope = nullptr;
}

static scope_binding **
find(tu_pil_state *state, tu_scope_monitor *monitor)
{
   auto **link = &state->bindings;
   while (*link && (*link)->monitor != monitor)
      link = &(*link)->next;
   return link;
}

bool
tu_pil_detach_monitors(tu_device *dev, uint32_t count, tu_scope_monitor **monitors)
{
   auto *state = dev->pil_scope;
   if (!state)
      return true;
   std::lock_guard<std::mutex> guard(state->lock);
   /* Validate the whole batch before detaching any recorded primary. */
   for (uint32_t i = 0; i < count; i++) {
      auto *item = *find(state, monitors[i]);
      if (item && item->preparing)
         return false;
      if (!item || (item->recorded && !item->last_queue))
         continue;
      VkResult rc = completed(dev, item);
      if (rc != VK_SUCCESS && rc != VK_ERROR_DEVICE_LOST)
         return false;
   }
   for (uint32_t i = 0; i < count; i++) {
      auto **link = find(state, monitors[i]);
      if (*link)
         erase(dev, link);
   }
   return true;
}

static uint32_t
begin(tu_device *dev, scope_kind kind, const void *target, tu_scope_monitor *monitor)
{
   auto *state = dev->pil_scope;
   if (!state || !tu_scope_monitor_uses_device(monitor, tu_device_to_handle(dev)))
      return invalid;
   std::lock_guard<std::mutex> guard(state->lock);
   if (!state->enabled)
      return unavailable;
   for (auto **link = &state->bindings; *link;) {
      auto *it = *link;
      if (it->monitor == monitor) {
         /* The layer reuses a monitor once it has read the previous recording.
          * A queue scope ends with its own fence; a command recording has
          * none and is finished when its last submission has completed, or
          * when it was never submitted. */
         if (it->kind != scope_kind::command && !it->completion)
            return invalid;
         /* The recording still owns its marker and register-snapshot state
          * until command_end (or cancellation), including before first submit. */
         if (it->preparing || (it->kind == scope_kind::command && !it->recorded))
            return unavailable;
         if ((it->completion || it->last_queue) && completed(dev, it) != VK_SUCCESS)
            return unavailable;
         erase(dev, link);
         continue;
      }
      if (it->target == target && !it->completion)
         return invalid;
      link = &it->next;
   }
   auto *item = new (std::nothrow) scope_binding{};
   if (!item)
      return unavailable;
   item->kind = kind;
   item->target = target;
   item->monitor = monitor;
   item->next = state->bindings;
   state->bindings = item;
   return success;
}

static bool
recording(tu_cmd_buffer *cmd)
{
   return cmd && cmd->vk.state == MESA_VK_COMMAND_BUFFER_STATE_RECORDING &&
          !(cmd->vk.pool->flags & VK_COMMAND_POOL_CREATE_PROTECTED_BIT) &&
          cmd->queue_family_index == TU_QUEUE_GENERAL;
}

static VkResult arm_context(VkCommandBuffer command, tu_scope_monitor *monitor);

static uint32_t VKAPI_CALL
command_begin(VkCommandBuffer command, tu_scope_monitor *monitor)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, command);
   if (!recording(cmd))
      return invalid;
   uint32_t result = begin(cmd->device, scope_kind::command, cmd, monitor);
   if (result != success || !cmd->device->pil_scope->sdk)
      return result;
   VkResult rc = arm_context(command, monitor);
   if (rc != VK_SUCCESS) {
      mesa_logw_once("PIL command monitor could not arm recording: %d usage=%#x deferred=%d", rc, cmd->usage_flags, cmd->deferred_recording);
      tu_pil_cancel_command(cmd);
      return unavailable;
   }
   cmd->pil_sdk_draws = true;
   cmd->pil_stages = cmd->device->pil_scope->mode == 1;
   return success;
}

/* Command-local working storage. A primary that requests this monitor is not
 * simultaneously executable. Its completed v33 copy is owned by the submission.
 * Keep the switch cursors outside the region that the v33 packer consumes. */


static void
set_user_amble(tu_cs *cs, const tu_cs_entry &entry, bool away)
{
   tu_cs_emit_pkt7(cs, CP_SET_AMBLE, 3);
   tu_cs_emit_qw(cs, entry.size ? entry.bo->iova + entry.offset : 0);
   tu_cs_emit(cs, CP_SET_AMBLE_2_DWORDS(entry.size / 4) |
                  CP_SET_AMBLE_2_TYPE(away ? POSTAMBLE_AMBLE_TYPE : PREAMBLE_AMBLE_TYPE));
}

static void
store_word(tu_cs *cs, uint64_t address, uint32_t value)
{
   tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 3);
   tu_cs_emit_qw(cs, address);
   tu_cs_emit(cs, value);
}

static void
scope_cursor(tu_cs *cs, bool reload, uint64_t address)
{
   tu_cs_emit_pkt7(cs, CP_SCOPE_CNTL, 3);
   tu_cs_emit(cs, reload ? 9u << 28 : a830_save_cursor);
   tu_cs_emit_qw(cs, address);
}

/* Program the A830 low-overhead vertex route for the four leases in this
 * recording. All destinations are in the primary's bounded, private atlas. */
static void
scope_reg(tu_cs *cs, unsigned reg, uint32_t value)
{
   tu_cs_emit_pkt4(cs, reg, 1);
   tu_cs_emit(cs, value);
}

/* The scope samples at every draw completion while a cluster trigger is
 * set, not only at the driver's markers: skipping the markers of the draws
 * past the budget still filled an 8192-record test ring and hung the GPU.
 * Clear the triggers instead; the recording reports no results. */
static void
stop_scope_triggers(tu_cmd_buffer *cmd, tu_cs *cs)
{
   VkResult rc = tu_cs_reserve_space(cs, 2 * cmd->pil_trigger_count);
   if (rc != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, rc);
      return;
   }
   for (unsigned t = 0; t < cmd->pil_trigger_count; t++)
      scope_reg(cs, cmd->pil_triggers[t], 0);
}

static void
match_config(tu_cs *cs, uint32_t reg, uint32_t expected, uint64_t dst)
{
   store_word(cs, dst, 0);
   tu_cs_emit_pkt7(cs, CP_COND_REG_EXEC, 3);
   tu_cs_emit(cs, CP_COND_REG_EXEC_0_MODE(REG_COMPARE_IMM) | reg);
   tu_cs_emit(cs, expected);
   tu_cs_emit(cs, 4);
   store_word(cs, dst, 1);
}

static void
scope_mailbox(tu_cs *cs, uint32_t tag, uint32_t kind)
{
   tu_cs_emit_pkt7(cs, CP_SCOPE_CNTL, 3);
   tu_cs_emit(cs, a830_marker);
   tu_cs_emit(cs, tag);
   tu_cs_emit(cs, kind);
}

static void
scope_marker(tu_cs *cs, uint32_t tag, uint32_t kind)
{
   scope_mailbox(cs, tag, kind);
   tu_cs_emit_pkt7(cs, CP_SCOPE_CNTL, 1);
   tu_cs_emit(cs, a830_sample);
}

static bool
stage_surface_supported(const tu_cmd_buffer *cmd)
{
   const auto *pass = cmd->state.pass;
   return pass && cmd->state.framebuffer && pass->subpass_count == 1 &&
          !pass->has_fdm && pass->subpasses[0].samples <= 8;
}

/* Use fixed destinations in the recording's private BO. Each GMEM tile
 * saves its range before draw_cs is called again. Every measurement carries
 * its command-local marker, checked against the actual GPU trace on read. */
static void
snapshot_lanes(tu_cmd_buffer *cmd, tu_cs *cs, uint32_t tag)
{
   auto *raw = cmd->pil_raw;
   if (!raw || raw->overflow)
      return;
   const unsigned id = tag & 0x3fffff;
   if (id >= raw_ordinals) {
      raw->overflow = true;
      return;
   }
   const unsigned row = 2 * id + (((tag >> 22) & 31) != 3) +
                        ((tag >> 27) == 1 ? raw_ordinals * 2 : 0);
   uint64_t dst = cmd->pil_context_bo->iova + raw->offset + row * raw->stride();
   tu_cs_emit_wfi(cs);
   tu_cs_emit_pkt7(cs, CP_BARRIER, 1);
   tu_cs_emit(cs, 1);
   store_word(cs, dst, tag);
   /* Record the BR switch-away generation beside each endpoint. KGSL leases
    * count globally, so a delta spanning another context cannot be used. */
   tu_cs_emit_pkt7(cs, CP_MEMCPY, 5);
   tu_cs_emit(cs, 1);
   tu_cs_emit_qw(cs, cmd->pil_context_bo->iova + raw->offset - 24);
   tu_cs_emit_qw(cs, dst + 4);
   for (unsigned i = 0; i < raw->count; ++i)
      cs->reg_to_mem(dst + 8 * (1 + i), {.reg = raw->regs[i]}, {.cnt = 2, .is_64b = true});
   if ((tag >> 27) == TU_PIL_STAGE_DISPATCH) {
      for (unsigned i = 0; i < raw->dispatch_count; ++i)
         cs->reg_to_mem(dst + 8 * (1 + raw->count + i), {.reg = raw->dispatch_regs[i]},
                        {.cnt = 2, .is_64b = true});
   }
   tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
   tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
}

/* The DBGC producer and its triggers are not part of the context that a
 * switch saves; only the scope state of each CP is saved and restored by the
 * firmware. The switch-away amble therefore stops the producer: left running,
 * its triggers fire on the other context's draws and it writes this
 * recording's records through the other context's page table (on Odin3 the
 * other context hangs, also with QGL's ambles reproduced in Turnip).
 *
 * The switch-back amble must not restart it. On Odin3 (A830, SQE 0x01500081)
 * writing the DBGC trigger registers in a PREAMBLE_AMBLE_TYPE amble left HLSQ
 * busy: BR later waited for WFI_PEND_CTR forever at a compute dispatch's sync
 * point and KGSL reported "Preemption Fault: cur=2 ... next=0" (GoW4 RenderDoc
 * replays under RB0 preemption pressure, 2026-12-01). Starting the producer
 * there has no effect, as the firmware then restores the stopped scope state.
 *
 * So the command stream restarts it before the next sample, the way the
 * scope starts: idle the pipeline, then run the same configuration IB. While
 * the scope runs, the conditional skips both. */
static void
restart_stopped_scope(tu_cmd_buffer *cmd, tu_cs *cs)
{
   if (!cmd->pil_restart.size || cmd->pil_ring_full)
      return;
   tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) | CP_COND_REG_EXEC_0_BR);
   tu_cs_emit_pkt7(cs, CP_COND_REG_EXEC, 3);
   tu_cs_emit(cs, CP_COND_REG_EXEC_0_MODE(REG_COMPARE_IMM) | 0x7d5);
   tu_cs_emit(cs, cmd->pil_restart_start);
   tu_cs_emit(cs, 1);
   // Scope running: the NOP skips the restart.
   tu_cs_emit_pkt7(cs, CP_NOP, 6);
   tu_cs_emit_wfi(cs);
   tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
   tu_cs_emit_ib(cs, &cmd->pil_restart);
   tu_cond_exec_end(cs);
}

// The stage mailbox is sampled around execution of the real draw IB. Both
// the sysmem and GMEM paths use Render (3); the VSC pass uses VizPass (1).
void
tu_pil_stage_boundary(tu_cmd_buffer *cmd, tu_cs *cs, unsigned stage, bool end)
{
   if (!cmd->pil_context_active || !cmd->pil_sdk_draws)
      return;
   // In the draw trace a dispatch is a row like a draw: the layer gives it the
   // next ordinal (pil_count_non_draw ran before tu_dispatch). Unlike a draw,
   // nothing samples at its completion, so the end marker carries its own
   // sample, which the pipeline takes after the dispatch.
   if (stage == TU_PIL_STAGE_DISPATCH && !cmd->pil_stages) {
      if (cmd->state.pass || cmd->pil_context_draw >= 0x400000)
         return;
      if (2ull * cmd->pil_context_draw > cmd->pil_sample_budget) {
         if (!cmd->pil_ring_full)
            stop_scope_triggers(cmd, cs);
         cmd->pil_ring_full = true;
         return;
      }
      VkResult result = tu_cs_reserve_space(cs, cmd->pil_raw ? 96 + 4 * cmd->pil_raw->dispatch_count : 32);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }
      // Drain earlier graphics before the baseline and the dispatch before
      // the endpoint. A switch at either wait must precede the scope restart.
      const bool isolated = cmd->pil_isolated_dispatches;
      if (isolated || (end && cmd->pil_restart.size))
         tu_cs_emit_wfi(cs);
      restart_stopped_scope(cmd, cs);
      // v33 DrawtypeDispatch (5) lets PIL create a compute-only surface.
      const unsigned op = end ? (isolated ? 5 : 1) : 3;
      const unsigned sample_stage = isolated ? unsigned(TU_PIL_STAGE_DISPATCH) : 3u;
      const uint32_t tag = (sample_stage << 27) | (op << 22) | cmd->pil_context_draw;
      snapshot_lanes(cmd, cs, tag);
      scope_marker(cs, tag, 2);
      if (isolated) {
         // SCOPE_CNTL requests a sample asynchronously in each cluster. Keep the next
         // launch out of this sample, including a single wave which can finish before
         // the SP has latched the baseline. Use the A8XX performance-query barrier.
         tu_cs_emit_wfi(cs);
         tu_cs_emit_pkt7(cs, CP_BARRIER, 1);
         tu_cs_emit(cs, 1);
         tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
      }
      return;
   }
   // Dispatch and standalone transfers run on the command stream outside a render pass.
   if (stage == TU_PIL_STAGE_DISPATCH || stage == TU_PIL_STAGE_BLIT) {
      if (!cmd->pil_stages || cmd->state.pass)
         return;
   } else if (cmd->pil_stages ? !stage_surface_supported(cmd) : (stage != 1 && stage != 3)) {
      return;
   }
   VkResult result = tu_cs_reserve_space(cs, 32);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }
   restart_stopped_scope(cmd, cs);
   const uint32_t event = end ? 2 : 1;
   scope_marker(cs, (stage << 16) | event, 1);
}

/* shadPS4 RenderDoc for Pico profiling (Odin3, A830). Turnip records the GMEM
 * loads of a render pass at the start of draw_cs, inside its GMEM-only block.
 * With the Render markers around the call of draw_cs, a bin therefore emitted
 * Render begin, the load stages, then Render end. PIL does not nest stages:
 * in GoW4 title-menu replays every bin with a GMEM load (292 of 292) reported
 * the loads and the store but no Render stage, so the bin's draw time was in
 * no stage. Begin Render in that GMEM-only block instead, after the loads,
 * so that a bin reads Load, Render, Store. The sysmem and binning
 * executions of draw_cs skip the block. Returns whether the marker was
 * recorded; then the tile does not begin Render itself.
 * TU_DEBUG=pilnestedloads restores the old order for comparison. */
bool
tu_pil_gmem_render_begin(tu_cmd_buffer *cmd, tu_cs *cs)
{
   if (!cmd->pil_context_active || !cmd->pil_sdk_draws || !cmd->pil_stages ||
       !stage_surface_supported(cmd) || TU_DEBUG(PIL_NESTED_LOADS))
      return false;
   tu_pil_stage_boundary(cmd, cs, 3, false);
   return true;
}

/* shadPS4 RenderDoc for Pico profiling (Odin3, A830). RenderDoc's per-draw
 * GPU Duration (renderdoccmd analyze stages --draw-timing, counters 1) brackets
 * every draw with a pair of timestamp queries. Turnip writes a timestamp of a
 * render pass in draw_cs, so in GMEM it is written in every bin and the query
 * keeps the last bin's value: in GoW4 title-menu replays a draw's time was its
 * time in the last bin only (one 14-bin pass summed to 114 us of draws against
 * 579 us in u_trace, with 0.2 us of draws in its last bin). In the replays
 * that load PIL (TU_DEBUG=pil_readback), add the time over the bins instead.
 * Only for timestamps that the primary itself records in a render pass that
 * it renders: a secondary's or a suspended pass's tiles are emitted elsewhere.
 * TU_DEBUG=piltslastbin keeps the last bin's value for comparison. */
bool
tu_pil_bin_timestamps(const tu_cmd_buffer *cmd)
{
   return cmd->device->pil_scope && cmd->state.pass &&
          cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
          !cmd->state.suspending && !cmd->state.resuming &&
          !TU_DEBUG(PIL_TS_LAST_BIN);
}

/* shadPS4 RenderDoc for Pico profiling (Odin3, A830). Concurrent binning
 * (TU_DEBUG=forcecb; upstream leaves it off) runs the binning pass on BV, so
 * its stage and draw records land in the BV record stream. Only an instance
 * that allows concurrent binning brings BV into the PIL scope; otherwise BV
 * has nothing to record and the scope stays on BR, as before. */
static bool
tu_pil_bv_scope(const tu_cmd_buffer *cmd)
{
   return cmd->device->physical_device->info->chip >= 7 &&
          cmd->device->instance->drirc.perf.allow_concurrent_binning;
}

/* PIL (libQProfilerInterface.so of RenderDoc for Pico 2026.8) keeps what it
 * parses per "marker buffer type": the {5, 6, submission, 33, type, 1} marker
 * that pack_v33() writes at the start of each stream selects it, 0 for the BR
 * stream and 1 for the BV stream. After a command buffer it pairs the n-th
 * surface of type 0 with the n-th surface of type 1; the stages of that type
 * 1 surface become the type 0 surface's concurrentBinningData, which stays
 * null when the type 1 surface has no stage. So BV needs a surface packet for
 * every surface that BR describes, in the same order, see tu_pil_surface().
 * With surfaces on BR only, PIL had no type 1 surface to give the BV Binning
 * stages to and reported no concurrent binning (GoW4 title-menu replays).
 *
 * Only the rendering stages trace gets them. A drawcall trace builds its
 * rows from the BR stream alone and has no use for BV surfaces, and there
 * they do harm: BV writes the packet while BR samples its draws, and with a
 * metric that takes many records per sample (Fragment Instructions, 40 per
 * sample in the 531-draw command buffer) the BV stream lost the middle pairs
 * of one surface packet in every replay. PIL then failed to parse the
 * command buffer ("Invalid packet data type") and returned none of its 422
 * rows; without BV surfaces all of them came back.
 * TU_DEBUG=pilnobvsurfaces leaves the surfaces off BV for comparison. */
static bool
tu_pil_bv_surfaces(const tu_cmd_buffer *cmd)
{
   if (!cmd->pil_stages || !tu_pil_bv_scope(cmd) || TU_DEBUG(PIL_NO_BV_SURFACES))
      return false;
   mesa_logi_once("PIL: surfaces are described on BV too, for concurrent binning");
   return true;
}

/* The always-write mailbox takes pairs in reverse dword order. */
template <size_t N> static void
scope_data_packet(tu_cs *cs, const uint32_t (&words)[N])
{
   static_assert(N % 2 == 0);
   for (unsigned i = 0; i < N; i += 2) {
      tu_cs_emit_pkt7(cs, CP_SCOPE_CNTL, 3);
      tu_cs_emit(cs, 2u << 28);
      tu_cs_emit(cs, words[i + 1]);
      tu_cs_emit(cs, words[i]);
   }
}

void
tu_pil_raw_tile(tu_cmd_buffer *cmd, tu_cs *cs, bool end)
{
   if (!cmd->pil_context_active || !cmd->pil_raw || !cmd->state.rp.pil_first_raw_draw)
      return;
   auto *raw = cmd->pil_raw;
   const unsigned first = cmd->state.rp.pil_first_raw_draw * 2;
   const unsigned limit = (cmd->pil_context_draw + 1) * 2;
   if (raw->overflow || first >= limit || limit > raw_ordinals * 2 ||
       limit - first > raw_rows - raw->next_tile_row) {
      raw->overflow = true;
      return;
   }
   if (tu_cs_reserve_space(cs, 20) != VK_SUCCESS) {
      raw->overflow = true;
      return;
   }
   if (end) {
      const uint64_t base = cmd->pil_context_bo->iova + raw->offset;
      tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
      tu_cs_emit_pkt7(cs, CP_MEMCPY, 5);
      tu_cs_emit(cs, (limit - first) * raw->stride() / 4);
      tu_cs_emit_qw(cs, base + first * raw->stride());
      tu_cs_emit_qw(cs, base + raw->next_tile_row * raw->stride());
      tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
   }
   const uint32_t token[] = {raw_tile_token, end ? 0 : raw->next_tile_row - first};
   scope_data_packet(cs, token);
   if (end)
      raw->next_tile_row += limit - first;
}

// The SDK consumes NewBin (marker 2) before attaching subsequent stage indices.
void
tu_pil_bin(tu_cmd_buffer *cmd, tu_cs *cs, uint32_t x, uint32_t y, VkExtent2D bins)
{
   if (!cmd->pil_context_active || !cmd->pil_stages || !stage_surface_supported(cmd))
      return;
   VkResult rc = tu_cs_reserve_space(cs, 24);
   if (rc != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, rc);
      return;
   }
   const uint32_t words[12] = {5, 2, x, y, 0, 0, bins.width, bins.height};
   scope_data_packet(cs, words);
}

static void
command_identity(tu_cs *cs, tu_cmd_buffer *cmd, bool end)
{
   const uint64_t handle = (uintptr_t)tu_cmd_buffer_to_handle(cmd);
   const uint32_t words[12] = {5, end ? 9u : 8u, uint32_t(handle), uint32_t(handle >> 32),
                               cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY,
                               cmd->pil_context_draw};
   scope_data_packet(cs, words);
}

/* v33 surface for a single subpass. Describe the selected render path
 * before either the visibility pass or the first execution of the draw IB. */
void
tu_pil_surface(tu_cmd_buffer *cmd, tu_cs *cs, bool gmem, bool hw_binning,
               uint32_t tiles, VkExtent2D tile_size)
{
   if (!cmd->pil_context_active || !cmd->pil_sdk_draws)
      return;
   const auto *pass = cmd->state.pass;
   const auto *fb = cmd->state.framebuffer;
   if (!pass || !fb || pass->subpass_count != 1 || (gmem && pass->has_fdm))
      return;
   const auto &subpass = pass->subpasses[0];
   if (cmd->pil_stages ? !stage_surface_supported(cmd) : (subpass.color_count > 3 || subpass.samples > 8))
      return;
   uint32_t color_targets = 0, color_bytes = 0, tiled = 0, compressed = 0;
   for (uint32_t i = 0; i < subpass.color_count; i++) {
      uint32_t att = subpass.color_attachments[i].attachment;
      if (att == VK_ATTACHMENT_UNUSED || !cmd->state.attachments[att])
         continue;
      const auto *view = cmd->state.attachments[att];
      ++color_targets;
      unsigned bytes = vk_format_get_blocksize(pass->attachments[att].format);
      color_bytes = MAX2(color_bytes, bytes);
      if (fdl_tile_mode(&view->image->layout[0], view->vk.base_mip_level))
         tiled |= 4u;
      if (view->view.ubwc_enabled)
         compressed |= 4u;
   }
   uint32_t depth = 0, stencil = 0;
   uint32_t ds = subpass.depth_stencil_attachment.attachment;
   if (ds != VK_ATTACHMENT_UNUSED) {
      auto format = pass->attachments[ds].format;
      if (subpass.depth_used && vk_format_has_depth(format))
         depth = vk_format_get_component_bits(format, UTIL_FORMAT_COLORSPACE_ZS, 0);
      if (subpass.stencil_used && vk_format_has_stencil(format))
         stencil = vk_format_get_component_bits(format, UTIL_FORMAT_COLORSPACE_ZS, 1);
      const auto *view = cmd->state.attachments[ds];
      const uint32_t aspects = (depth ? 2u : 0u) | (stencil ? 1u : 0u);
      if (view && fdl_tile_mode(&view->image->layout[0], view->vk.base_mip_level))
         tiled |= aspects;
      if (view && view->view.ubwc_enabled)
         compressed |= aspects;
   }
   const bool dynamic = cmd->pil_stages && pass == &cmd->dynamic_pass;
   const uint64_t surface = dynamic ? cmd->pil_dynamic_surface : (uintptr_t)fb;
   const uint64_t render_pass = dynamic ? 0 : (uintptr_t)pass;
   const uint64_t cb = (uintptr_t)tu_cmd_buffer_to_handle(cmd);
   const uint32_t views = MAX2(1u, util_bitcount(subpass.multiview_mask));
   // These are the subpass's configured attachment transfers per bin.
   // Conditional tile execution does not change the surface description.
   uint32_t loads = 0, stores = 0;
   if (gmem) {
      for (uint32_t i = 0; i < pass->attachment_count; ++i) {
         const auto &att = pass->attachments[i];
         if (!att.gmem)
            continue;
         loads += att.load || att.load_stencil;
         stores += att.store || att.store_stencil;
      }
   }
   const uint32_t render_mode = gmem ? (hw_binning ? 1 : 2) : 0;
   const uint32_t words[18] = {
      3, fb->width, fb->height,
      color_targets | (uint32_t(subpass.samples) << 4) | (stencil << 8) |
         (depth << 16) | (color_bytes << 24),
      tiles, tile_size.width, tile_size.height, uint32_t(surface), uint32_t(surface >> 32),
      render_mode | (tiled << 15) | (compressed << 12), 0, views | ((gmem ? views : 0) << 16),
      uint32_t(cb), uint32_t(cb >> 32), uint32_t(render_pass), uint32_t(render_pass >> 32),
      loads | (stores << 16), 0,
   };
   if (!tu_pil_bv_surfaces(cmd)) {
      VkResult result = tu_cs_reserve_space(cs, ARRAY_SIZE(words) * 2);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }
      scope_data_packet(cs, words);
      return;
   }
   /* Every surface needs its BV counterpart, in the same order, whether or not
    * this pass bins on BV (see tu_pil_bv_surfaces()). Describe it to both CPs
    * here, before the pass decides on concurrent binning, so that the BV
    * Binning stage follows it. Outside the render pass sections that need
    * BOTH, Turnip keeps BR selected (patched at submit, see
    * tu7_set_thread_br_patchpoint()); restore that. */
   VkResult result = tu_cs_reserve_space(cs, 2 * (ARRAY_SIZE(words) * 2 + 4) + 4);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }
   tu7_thread_control(cs, CP_SET_THREAD_BOTH);
   for (unsigned pipe = 0; pipe < 2; pipe++) {
      tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) |
                             (pipe ? CP_COND_REG_EXEC_0_BV : CP_COND_REG_EXEC_0_BR));
      scope_data_packet(cs, words);
      tu_cond_exec_end(cs);
   }
   tu7_set_thread_br_patchpoint(cmd, cs, cmd->state.renderpass_cb_disabled);
}

static void
bind_vertex_stream(tu_cs *cs, const scope_binding *item, unsigned pipe, bool restore)
{
   const auto &stream = item->layout.streams[pipe];
   const unsigned base = pipe ? __DBGC_CFG_GBIF_BV_PERF_CNTR_BASE<A8XX>({}).reg :
                                __DBGC_CFG_GBIF_BR_PERF_CNTR_BASE<A8XX>({}).reg;
   tu_cs_emit_pkt4(cs, base, 3);
   tu_cs_emit_qw(cs, item->source_iova + stream.payload_offset);
   tu_cs_emit(cs, stream.capacity_records - 1);
   if (!restore) {
      scope_reg(cs, pipe ? DBGC_GBIF_BV_PERF_CNTR_WRITE_POINTER(A8XX).reg :
                           DBGC_GBIF_BR_PERF_CNTR_WRITE_POINTER(A8XX).reg, 0);
      tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
   }
}

// A830 mode 5 inherits the command stream's active CPs for this IB call.
// Switch-back ambles embed the same words without nesting an IB.
static constexpr uint32_t vertex_config_dwords = 121;
// A830 vendor mode 5 combines scope mode 2 with its two default DBGC
// configuration bits. Mode 2 alone accepts CP events but produces no records.
static constexpr uint32_t a830_vertex_scope_config = 2u | (1u << 4) | (1u << 8);

/* Discovery only: TU_PIL_SEL=reg:value,... ORs values into the scope
 * configuration registers below. */
struct sel_override { uint16_t reg; uint32_t value; };
static const sel_override *
sel_overrides(unsigned *count)
{
   static sel_override items[128];
   static unsigned n = 0;
   static std::once_flag once;
   std::call_once(once, [] {
      const char *env = os_get_option("TU_PIL_SEL");
      /* "all": every cluster trigger and every select bit, BR and BV. */
      if (env && !strcmp(env, "all")) {
         static constexpr uint16_t trig[] = {0x701, 0x702, 0x703, 0x704, 0x707, 0x708, 0x709, 0x70a, 0x70f,
                                             0x7a1, 0x7a2, 0x7a3, 0x7a4, 0x7a5, 0x7a6, 0x7a7,
                                             0x7a8, 0x7a9, 0x7aa, 0x7ab, 0x7ac};
         static sel_override all[128];
         unsigned k = 0;
         for (uint16_t reg : trig)
            all[k++] = {reg, 1};
         auto sel = [&](uint16_t first, uint16_t last) {
            for (uint16_t reg = first; reg <= last; reg++)
               all[k++] = {reg, 0xffffffff};
         };
         sel(0x710, 0x716); sel(0x720, 0x724); sel(0x730, 0x732); sel(0x740, 0x740);
         sel(0x7ad, 0x7c3); sel(0x7c5, 0x7d3);
         memcpy(items, all, MIN2(k, ARRAY_SIZE(items)) * sizeof(items[0]));
         n = MIN2(k, (unsigned)ARRAY_SIZE(items));
         mesa_logi("PIL discovery select: all clusters (%u registers)", n);
         return;
      }
      /* T<reg>[,<reg>[=<mask>]]...: every BR and BV cluster trigger, plus the
       * listed select registers (all bits unless a hex mask follows '='). */
      if (env && env[0] == 'T') {
         static constexpr uint16_t trig[] = {0x701, 0x702, 0x703, 0x704, 0x707, 0x708, 0x709, 0x70a, 0x70f,
                                             0x7a1, 0x7a2, 0x7a3, 0x7a4, 0x7a5, 0x7a6, 0x7a7,
                                             0x7a8, 0x7a9, 0x7aa, 0x7ab, 0x7ac};
         for (uint16_t reg : trig)
            items[n++] = {reg, 1};
         const char *p = env + 1;
         while (*p && n < ARRAY_SIZE(items)) {
            char *end = nullptr;
            unsigned long reg = strtoul(p, &end, 16);
            if (end == p)
               break;
            unsigned long mask = 0xffffffff;
            if (*end == '=')
               mask = strtoul(end + 1, &end, 16);
            items[n++] = {uint16_t(reg), uint32_t(mask)};
            if (*end != ',')
               break;
            p = end + 1;
         }
         mesa_logi("PIL discovery select: %s (%u registers)", env, n);
         return;
      }
      /* [b]s<N> / [b]u<N>: select word N of every sliced / unsliced cluster
       * of BR (or BV with the b prefix), with all triggers of that set. */
      if (env && (env[0] == 's' || env[0] == 'u' || (env[0] == 'b' && (env[1] == 's' || env[1] == 'u')))) {
         const bool bv = env[0] == 'b';
         const bool sliced = env[bv] == 's';
         const unsigned word = atoi(env + bv + 1);
         struct cluster { uint16_t trig, sel, words; };
         static constexpr cluster br_s[] = {{0x7a1, 0x7ad, 4}, {0x7a2, 0x7b1, 4}, {0x7a3, 0x7b5, 2}, {0x7a4, 0x7b7, 3},
                                            {0x7a5, 0x7ba, 4}, {0x7a6, 0x7be, 2}, {0x7a7, 0x7c0, 4}};
         static constexpr cluster br_u[] = {{0x701, 0x710, 3}, {0x702, 0x713, 2}, {0x703, 0x715, 1},
                                            {0x704, 0x716, 1}, {0x707, 0x720, 2}};
         static constexpr cluster bv_s[] = {{0x7a8, 0x7c5, 4}, {0x7a9, 0x7c9, 4}, {0x7aa, 0x7cd, 2}, {0x7ab, 0x7cf, 3},
                                            {0x7ac, 0x7d2, 2}};
         static constexpr cluster bv_u[] = {{0x708, 0x722, 3}, {0x709, 0x730, 2}, {0x70a, 0x732, 1}, {0x70f, 0x740, 1}};
         const cluster *set = bv ? (sliced ? bv_s : bv_u) : (sliced ? br_s : br_u);
         const unsigned size = bv ? (sliced ? ARRAY_SIZE(bv_s) : ARRAY_SIZE(bv_u))
                                  : (sliced ? ARRAY_SIZE(br_s) : ARRAY_SIZE(br_u));
         for (unsigned i = 0; i < size; i++) {
            items[n++] = {set[i].trig, 1};
            if (word < set[i].words)
               items[n++] = {uint16_t(set[i].sel + word), 0xffffffff};
         }
         mesa_logi("PIL discovery select: %s word %u (%u registers)", env, word, n);
         return;
      }
      while (env && *env && n < ARRAY_SIZE(items)) {
         char *end = nullptr;
         unsigned long reg = strtoul(env, &end, 16);
         if (!end || *end != ':')
            break;
         unsigned long value = strtoul(end + 1, &end, 16);
         items[n++] = {uint16_t(reg), uint32_t(value)};
         mesa_logi("PIL discovery select %#lx |= %#lx", reg, value);
         if (!end || *end != ',')
            break;
         env = end + 1;
      }
   });
   *count = n;
   return items;
}

static uint32_t
sel_override_value(unsigned reg)
{
   unsigned n;
   const sel_override *items = sel_overrides(&n);
   uint32_t value = 0;
   for (unsigned i = 0; i < n; i++)
      if (items[i].reg == reg)
         value |= items[i].value;
   return value;
}

/* Pipe whose stream a DBGC select word feeds, -1 if it is not a select word. */
static int
pil_select_pipe(unsigned reg)
{
   if ((reg >= 0x710 && reg <= 0x716) || reg == 0x720 || reg == 0x721 ||
       (reg >= 0x7ad && reg <= 0x7c3))
      return pipe_br;
   if ((reg >= 0x722 && reg <= 0x724) || (reg >= 0x730 && reg <= 0x732) || reg == 0x740 ||
       (reg >= 0x7c5 && reg <= 0x7d3))
      return pipe_bv;
   return -1;
}

/* Scoping start command for a producer batch size. */
static uint32_t
scope_start(uint32_t batch)
{
   return (batch << 8) | 0x10;
}

/* The A830 producer uses 64 entries per batch for the four vertex lanes.
 * TU_PIL_BATCH overrides it for experiments. */
static uint32_t
scope_batch(void)
{
   static uint32_t batch = 0;
   static std::once_flag once;
   std::call_once(once, [] {
      const char *env = os_get_option("TU_PIL_BATCH");
      batch = env && *env ? CLAMP(strtoul(env, nullptr, 0), 1ul, 4095ul) : 64;
      if (batch != 64)
         mesa_logi("PIL scope batch %u", batch);
   });
   return batch;
}

static void
emit_vertex_config(tu_cs *cs, const scope_binding *item)
{
   /* Write every trigger and select word: reset the clusters that the
    * preceding scope used but this one does not. */
   struct register_range { uint16_t first, last; };
   static constexpr register_range ranges[] = {
      {0x701, 0x704}, {0x708, 0x70a}, {0x710, 0x716},
      {0x7a1, 0x7a7}, {0x7a8, 0x7ac}, {0x7ad, 0x7c3}, {0x7c5, 0x7d3},
   };
   for (const auto &range : ranges) {
      tu_cs_emit_pkt4(cs, range.first, range.last - range.first + 1);
      for (unsigned reg = range.first; reg <= range.last; reg++) {
         tu_cs_emit(cs, item->config[reg - 0x700] | sel_override_value(reg));
      }
   }
   // The two header words are consumed before the list of user register pairs.
   static constexpr uint16_t unselected[] = {
      0x707, 0x70f, 0x720, 0x721, 0x722, 0x723, 0x724, 0x730, 0x731, 0x732, 0x740
   };
   tu_cs_emit_pkt7(cs, CP_NON_CONTEXT_REG_BUNCH, 2 + 2 * ARRAY_SIZE(unselected));
   tu_cs_emit_qw(cs, 0);
   for (unsigned reg : unselected) {
      tu_cs_emit(cs, reg);
      tu_cs_emit(cs, item->config[reg - 0x700] | sel_override_value(reg));
   }
   /* SDK mode-5 options 0xd5/0xd7 both request bit 6. The provider
    * includes that bit in both timestamp-trigger selections. */
   scope_reg(cs, 0x742, 0x12);
   scope_reg(cs, 0x743, 0x12);
   scope_reg(cs, 0x7a0, a830_vertex_scope_config);
   scope_reg(cs, 0x700, a830_vertex_scope_config);

   /* Rewriting the start command while active would reset the producer. */
   const uint32_t batch = item->batch;
   const uint32_t start = scope_start(batch);
   tu_cs_emit_pkt7(cs, CP_COND_REG_EXEC, 3);
   tu_cs_emit(cs, CP_COND_REG_EXEC_0_MODE(REG_COMPARE_IMM) | 0x7d5);
   tu_cs_emit(cs, start);
   tu_cs_emit(cs, 1);
   // The conditional skips either the NOP header or both register writes.
   tu_cs_emit_pkt7(cs, CP_NOP, 4);
   scope_reg(cs, 0x7d5, start);
   scope_reg(cs, 0x754, start);
   tu_cs_emit_pkt7(cs, CP_SCOPE_CNTL, 3);
   tu_cs_emit(cs, 4u << 28);
   tu_cs_emit(cs, (2u << 16) | batch);
   tu_cs_emit(cs, 0);
   tu_cs_emit_pkt7(cs, CP_SCOPE_CNTL, 3);
   tu_cs_emit(cs, a830_marker);
   tu_cs_emit(cs, 0x3fffff);
   tu_cs_emit(cs, 2);
}

/* stop_producer: write the two DBGC scoping commands (0x754, 0x7d5) that stop
 * the producer both CPs share. The command stream's final stop leaves that to
 * BR, after BV has drained its stream, see scope_context_boundary(). */
static void
stop_vertex_scope(tu_cs *cs, uint64_t cursor, bool final, bool command_marker = true,
                  bool stop_producer = true)
{
   if (command_marker)
      scope_marker(cs, 0x70001, 1);
   if (final) {
      tu_cs_emit_wfi(cs);
      tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
      tu_cs_emit_pkt7(cs, CP_SCOPE_CNTL, 1);
      tu_cs_emit(cs, 5u << 28);
   }
   tu_cs_emit_pkt7(cs, CP_SCOPE_CNTL, 1);
   tu_cs_emit(cs, a830_drain);
   scope_cursor(cs, false, cursor);
   if (stop_producer) {
      scope_reg(cs, 0x754, 1);
      scope_reg(cs, 0x7d5, 1);
   }
}

static tu_cs_entry
original_amble(tu_cmd_buffer *cmd, bool away)
{
   if (!cmd->pil_latency_ambles)
      return {};
   return away ? cmd->device->switch_away_amble_entry : cmd->device->switch_back_amble_entry;
}

/* Compose the existing Turnip callback inline. These command streams may run
 * in a firmware amble where another level of IB dispatch is not available. */
static VkResult
make_scope_ambles(tu_cmd_buffer *cmd, scope_binding *item, tu_cs_entry (&entries)[2][2])
{
   for (unsigned pipe = 0; pipe < 2; pipe++) {
      for (unsigned away = 0; away < 2; away++) {
         const auto base = original_amble(cmd, away);
         tu_cs sub;
         VkResult rc = tu_cs_begin_sub_stream(&cmd->sub_cs, base.size / 4 + 256, &sub);
         if (rc != VK_SUCCESS)
            return rc;
         if (base.size)
            tu_cs_emit_array(&sub, (const uint32_t *)((const uint8_t *)base.bo->map + base.offset),
                             base.size / 4);
         if (away) {
            stop_vertex_scope(&sub, item->source_iova + item->saved + 4 * pipe, false);
            if (item->raw.active() && pipe == pipe_br) {
               const uint64_t epoch = item->source_iova + item->saved + 40;
               tu_cs_emit_pkt7(&sub, CP_MEM_TO_MEM, 7);
               tu_cs_emit(&sub, CP_MEM_TO_MEM_0_WAIT_FOR_MEM_WRITES);
               tu_cs_emit_qw(&sub, epoch);
               tu_cs_emit_qw(&sub, epoch);
               tu_cs_emit_qw(&sub, epoch + 4);
            }
         } else {
            // Restore the stream only. The command stream restarts the
            // producer before its next sample, see restart_stopped_scope.
            bind_vertex_stream(&sub, item, pipe, true);
            scope_cursor(&sub, true, item->source_iova + item->saved + 4 * pipe);
         }
         store_word(&sub, item->source_iova + item->saved + 16 + 4 * (2 * pipe + away), 1);
         entries[pipe][away] = tu_cs_end_sub_stream(&cmd->sub_cs, &sub);
      }
   }
   return VK_SUCCESS;
}

/* Install both user callbacks as a pair for each physical CP. Keep the bin
 * preamble independent. Return the stream to its normal patchable BR mode. */
static VkResult
scope_context_boundary(tu_cmd_buffer *cmd, scope_binding *item, bool end,
                       bool resume_queue = false)
{
   tu_cs_entry config{}, entries[2][2]{};
   if (!end) {
      tu_cs sub;
      VkResult rc = tu_cs_begin_sub_stream(&cmd->sub_cs, vertex_config_dwords, &sub);
      if (rc != VK_SUCCESS)
         return rc;
      emit_vertex_config(&sub, item);
      config = tu_cs_end_sub_stream(&cmd->sub_cs, &sub);
      assert(config.size == vertex_config_dwords * sizeof(uint32_t));
      cmd->pil_restart = config;
      cmd->pil_restart_start = scope_start(item->batch);
      rc = make_scope_ambles(cmd, item, entries);
      if (rc != VK_SUCCESS)
         return rc;
   }
   auto *cs = &cmd->cs;
   VkResult rc = tu_cs_reserve_space(cs, 640);
   if (rc != VK_SUCCESS)
      return rc;
   if (!end && !resume_queue) {
      if (item->raw.active()) {
         store_word(cs, item->source_iova + item->saved + 40, 0);
         store_word(cs, item->source_iova + item->saved + 44, 1);
      }
      for (unsigned i = 0; i < 4; i++)
         store_word(cs, item->source_iova + 192 + 16 * i + 8, 0);
      // A serial primary may run only BR. Initialise skipped-pipe status here
      // so a later execution cannot reuse an earlier valid cursor or witness.
      for (unsigned pipe = 0; pipe < 2; pipe++) {
         store_word(cs, item->source_iova + item->layout.streams[pipe].status_offset + 8, 0);
         store_word(cs, item->source_iova + item->saved + 32 + 4 * pipe, 0);
         for (unsigned kind = 0; kind < 2; kind++)
            store_word(cs, item->source_iova + item->saved + 16 + 4 * (2 * pipe + kind), 0);
      }
      tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
   }
   const bool bv_scope = tu_pil_bv_scope(cmd);
   if (!bv_scope) {
      // A serial pass has no BV work. Starting its BV monitor unconditionally
      // lets BV reach the shared scope shutdown while BR is rendering the tile.
      // Use the same submit-time thread selection as the surrounding commands.
      if (cmd->device->pil_scope->sdk)
         tu7_set_thread_both_patchpoint(cmd, cs);
      else
         tu7_thread_control(cs, CP_SET_THREAD_BOTH);
   } else {
      /* With concurrent binning allowed, both pipes run the scope of every
       * command buffer: whether a pass bins on BV is only decided at submit
       * (resolve_cb_control_patchpoints()), and the submit-time selection
       * above resolves differently at the start and at the end. In GoW4
       * title-menu replays with TU_DEBUG=forcecb the command buffer whose
       * first pass bins on BV started the BV scope and never ended it (no
       * concurrent binning pass follows the end), which left the BV record
       * count at its UINT32_MAX sentinel: pack_v33() dropped every result of
       * that command buffer and PIL reported it as not instrumented.
       *
       * The two pipes must not end the scope at the same time: BR stops the
       * producer that both share, and with both ends running after a single
       * synchronization the GPU hung in the same replays (KGSL "gpu timeout",
       * BV still busy after its end while BR had gone on to the next command
       * buffer). So the end synchronizes the pipes (CP_THREAD_CONTROL
       * SYNC_THREADS, as KGSL uses it around a page table switch), lets BV
       * alone drain its stream, synchronizes again, and only then lets BR
       * drain its own and stop the producer. */
      tu7_thread_control(cs, CP_SET_THREAD_BOTH);
      if (end) {
         tu_cs_emit_wfi(cs);
         tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);
         tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
                        CP_THREAD_CONTROL_0_SYNC_THREADS);
         tu7_thread_control(cs, CP_SET_THREAD_BV);
      }
   }
   for (unsigned i = 0; i < 2; i++) {
      // The serialized end runs BV first.
      const unsigned pipe = (bv_scope && end) ? 1 - i : i;
      if (bv_scope && end && pipe == 0) {
         tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);
         tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
                        CP_THREAD_CONTROL_0_SYNC_THREADS);
      }
      const uint64_t saved = item->source_iova + item->saved + 4 * pipe;
      const uint64_t final = item->source_iova + item->layout.streams[pipe].status_offset + 8;
      tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) |
                         (pipe ? CP_COND_REG_EXEC_0_BV : CP_COND_REG_EXEC_0_BR));
      if (!end && !resume_queue) {
         const uint64_t data = item->source_iova + item->layout.streams[pipe].payload_offset;
         store_word(cs, data, 0xf1aa00c5);
         store_word(cs, saved, 0);
         store_word(cs, final, UINT32_MAX);
         tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
      } else if (end) {
         if (item->kind == scope_kind::command && cmd->device->pil_scope->sdk)
            command_identity(cs, cmd, true);
         stop_vertex_scope(cs, final, true, item->kind == scope_kind::command && !cmd->device->pil_scope->sdk,
                           !bv_scope || pipe == 0);
         store_word(cs, item->source_iova + item->saved + 32 + 4 * pipe, 1);
      }
      for (unsigned away = 0; away < 2; away++)
         set_user_amble(cs, end ? original_amble(cmd, away) : entries[pipe][away], away);
      if (!end)
         bind_vertex_stream(cs, item, pipe, false);
      tu_cond_exec_end(cs);
   }
   if (!end) {
      tu_cs_emit_wfi(cs);
      tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
      tu_cs_emit_ib(cs, &config);
      for (unsigned pipe = 0; pipe < 2; pipe++) {
         tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) |
                            (pipe ? CP_COND_REG_EXEC_0_BV : CP_COND_REG_EXEC_0_BR));
         if (resume_queue)
            scope_cursor(cs, true, item->source_iova + item->layout.streams[pipe].status_offset + 8);
         if (item->kind == scope_kind::command && cmd->device->pil_scope->sdk)
            command_identity(cs, cmd, false);
         if (item->kind == scope_kind::queue)
            scope_marker(cs, resume_queue ? 0x80002 : 0x80001, 1);
         else if (!cmd->device->pil_scope->sdk)
            scope_marker(cs, 0x70000, 1);
         const uint64_t check = item->source_iova + 128 + 32 * pipe;
         const uint32_t base = pipe ? 0x747 : 0x744;
         const uint64_t data = item->source_iova + item->layout.streams[pipe].payload_offset;
         match_config(cs, base, uint32_t(data), check);
         match_config(cs, base + 1, uint32_t(data >> 32), check + 4);
         match_config(cs, pipe ? 0x7c9 : 0x7b1, item->config[pipe ? 0xc9 : 0xb1], check + 8);
         match_config(cs, 0x7d5, scope_start(item->batch), check + 12);
         match_config(cs, 0x7a0, a830_vertex_scope_config, check + 16);
         tu_cond_exec_end(cs);
      }
   }
   tu7_set_thread_br_patchpoint(cmd, cs, false);
   if (end)
      cmd->pil_restart = {};
   return tu_cs_get_status(cs);
}

/* Records per pipe in a command-local ring. A sample writes one record per
 * selected counter of the pipe plus its marker and two timestamps. The A830
 * scope does not stop at the end of the ring: a command buffer that samples
 * more than it holds faults the GPU (device lost). Draws and dispatches may
 * use half of the ring, see pil_sample_budget; the rest is for the context,
 * surface and bin packets. The largest GoW4 command buffer has 949 draws and
 * dispatches, about 1900 samples. */
static constexpr uint32_t ring_samples = 8192;
static constexpr uint32_t min_ring_records = 16384, max_ring_records = 1u << 20;

static uint32_t
records_per_sample(const scope_binding *item, unsigned pipe)
{
   /* Count the discovery overrides too: they add records to every sample. */
   uint32_t selected = 0;
   for (unsigned reg = 0; reg < config_regs; reg++)
      if (pil_select_pipe(0x700 + reg) == (int)pipe)
         selected += util_bitcount(item->config[reg] | sel_override_value(0x700 + reg));
   return selected + 3 + (pipe == pipe_br ? item->raw.count : 0);
}

static VkResult
allocate_context(tu_device *dev, vk_object_base *parent, scope_binding *item)
{
   auto *state = dev->pil_scope;
   item->lane_count = state_lanes(state, item->lanes);
   scope_config(state, item->config);
   item->batch = scope_batch();
   item->unsampled_bv = false;
   item->unrouted = state->mixed_sample_points;
   for (unsigned i = 0; i < state->counter_count; i++) {
      item->unsampled_bv |= state->counters[i].unsampled;
      item->unrouted |= state->counters[i].unrouted;
   }
   item->generation = state->generation;
   item->raw = item->kind == scope_kind::command && !item->unrouted ? state->raw : tu_pil_raw_capture{};
   uint32_t capacity[2];
   for (unsigned pipe = 0; pipe < 2; pipe++)
      /* A power of two, in case the DBGC wraps its write pointer with the
       * size field as a mask. */
      capacity[pipe] = CLAMP(util_next_power_of_two(records_per_sample(item, pipe) * ring_samples),
                             min_ring_records, max_ring_records);
   const size_t bv_payload = context_header + size_t(capacity[0]) * 16;
   item->saved = bv_payload + size_t(capacity[1]) * 16;
   item->raw.offset = item->saved + 64;
   item->raw.next_tile_row = raw_ordinals * 4;
   const unsigned rows = item->raw.count ? raw_rows : (item->raw.dispatch_count ? 2 * raw_ordinals : 0);
   const size_t size = item->raw.offset + rows * item->raw.stride();
   tu_bo *bo = nullptr;
   VkResult rc = tu_bo_init_new(dev, parent, &bo, size, TU_BO_ALLOC_INTERNAL_RESOURCE,
                                "PIL scope context");
   if (rc != VK_SUCCESS)
      return rc;
   rc = tu_bo_map(dev, bo, nullptr);
   if (rc != VK_SUCCESS) {
      tu_bo_finish(dev, bo);
      return rc;
   }
   /* The GPU writes the rings; only the control words need a known state. */
   memset(bo->map, 0, context_header);
   memset((uint8_t *)bo->map + item->saved, 0, 64);
   tu_bo_sync_cache(dev, bo, 0, context_header, TU_MEM_SYNC_CACHE_TO_GPU);
   tu_bo_sync_cache(dev, bo, item->saved, 64, TU_MEM_SYNC_CACHE_TO_GPU);
   item->layout = {0, 2, {{96, context_header, capacity[0]}, {112, bv_payload, capacity[1]}},
                   item->lane_count, item->lanes};
   item->size = size;
   item->source = bo;
   item->source_iova = bo->iova;
   return VK_SUCCESS;
}

static VkResult
arm_context(VkCommandBuffer handle, tu_scope_monitor *monitor)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, handle);
   if (!recording(cmd) || !cmd->device->pil_scope || cmd->state.pass ||
       cmd->state.suspend_resume != SR_NONE || cmd->deferred_recording)
      return VK_ERROR_INITIALIZATION_FAILED;
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT) ||
       !cmd->device->physical_device->has_preemption || !has_pil_scope_layout(cmd->device))
      return VK_ERROR_FEATURE_NOT_PRESENT;
   auto *state = cmd->device->pil_scope;
   std::lock_guard<std::mutex> guard(state->lock);
   auto *item = *find(state, monitor);
   if (!state->enabled || !item || item->kind != scope_kind::command || item->target != cmd ||
       item->recorded || item->source || cmd->pil_context_bo)
      return VK_ERROR_INITIALIZATION_FAILED;
   VkResult rc = allocate_context(cmd->device, &cmd->vk.base, item);
   if (rc != VK_SUCCESS)
      return rc;
   tu_bo *bo = tu_bo_get_ref(item->source);
   cmd->pil_context_bo = bo;
   cmd->pil_trigger_count = 0;
   for (unsigned i = 0; i < state->counter_count; i++) {
      const uint16_t trigger = state->counters[i].trigger;
      bool known = !trigger;
      for (unsigned t = 0; t < cmd->pil_trigger_count; t++)
         known |= cmd->pil_triggers[t] == trigger;
      if (!known && cmd->pil_trigger_count < ARRAY_SIZE(cmd->pil_triggers))
         cmd->pil_triggers[cmd->pil_trigger_count++] = trigger;
   }
   cmd->pil_sample_budget = UINT32_MAX;
   for (unsigned pipe = 0; pipe < 2; pipe++) {
      cmd->pil_ring_offset[pipe] = item->layout.streams[pipe].payload_offset;
      if (pipe < item->layout.stream_count)
         cmd->pil_sample_budget =
            MIN2(cmd->pil_sample_budget,
                 item->layout.streams[pipe].capacity_records / records_per_sample(item, pipe) / 2);
   }
   cmd->pil_ring_full = false;
   ++state->recordings;
   cmd->pil_context_active = true;
   cmd->pil_context_draw = 0;
   cmd->pil_sdk_draws = false;
   cmd->pil_stages = false;
   cmd->pil_serialize_draws = state->serialize_draws;
   cmd->pil_isolated_dispatches = state->dispatch_client && serial_pil_counters(cmd->device);
   cmd->pil_raw = item->raw.active() ? &item->raw : nullptr;
   cmd->pil_frame_delimiter = false;
   /* On failure command_begin cancels the recording. Nothing was emitted to
    * the command stream, so the application's commands are unaffected. */
   return scope_context_boundary(cmd, item, false);
}

/* Stop the scope and restore the original ambles. Only running out of memory
 * can fail it, and then the command buffer is already in error. */
static bool
stop_context(tu_cmd_buffer *cmd, scope_binding *item)
{
   VkResult rc = scope_context_boundary(cmd, item, true);
   cmd->pil_context_active = false;
   cmd->pil_raw = nullptr;
   if (rc != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, rc);
      return false;
   }
   return true;
}

/* vkEndCommandBuffer without PI 85: stop the scope, keep no result. */
void
tu_pil_abandon_command(tu_cmd_buffer *cmd)
{
   auto *state = cmd->device->pil_scope;
   std::lock_guard<std::mutex> guard(state->lock);
   for (auto **link = &state->bindings; *link; link = &(*link)->next) {
      if ((*link)->kind == scope_kind::command && (*link)->target == cmd && !(*link)->recorded) {
         mesa_logw_once("PIL: command buffer ended without PI 85, its scope result is dropped");
         if (cmd->pil_context_active)
            stop_context(cmd, *link);
         erase(cmd->device, link);
         break;
      }
   }
   cmd->pil_context_active = false;
}

static uint32_t VKAPI_CALL
command_end(VkCommandBuffer command, tu_scope_monitor *monitor)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, command);
   if (!recording(cmd) || !cmd->device->pil_scope)
      return invalid;
   auto *state = cmd->device->pil_scope;
   std::lock_guard<std::mutex> guard(state->lock);
   auto **link = find(state, monitor);
   if (!*link || (*link)->kind != scope_kind::command || (*link)->target != cmd || (*link)->recorded)
      return invalid;
   const auto &draws = (*link)->draws;
   const bool valid = !draws.failed && draws.ordinal == draws.count;
   if (valid && (*link)->source && !cmd->state.pass && cmd->state.suspend_resume == SR_NONE) {
      if (cmd->pil_context_active && !stop_context(cmd, *link)) {
         erase(cmd->device, link);
         return unavailable;
      }
      cmd->pil_context_active = false;
      /* Make producer writes available to the command processor copy after
       * this primary. CP_MEMCPY itself reads sysmem. */
      auto *cache = &cmd->state.cache;
      TU_CALLX(cmd->device, tu_flush_for_access)(cache, TU_ACCESS_NONE, TU_ACCESS_SYSMEM_READ);
      cache->flush_bits |= TU_CMD_FLAG_CCU_CLEAN_COLOR | TU_CMD_FLAG_CACHE_CLEAN |
                           TU_CMD_FLAG_WAIT_MEM_WRITES | TU_CMD_FLAG_WAIT_FOR_IDLE |
                           TU_CMD_FLAG_WAIT_FOR_ME;
      TU_CALLX(cmd->device, tu_emit_cache_flush)(cmd);
      cmd->pil_draw_slots = nullptr;
      (*link)->recorded = true;
      (*link)->rows = cmd->pil_ring_full ? 0 : cmd->pil_context_draw;
      if (cmd->pil_ring_full) {
         mesa_logw("PIL: command buffer with %u draws and dispatches stopped sampling after %u to stay "
                   "within its record ring (triggers cleared); its results are dropped",
                   cmd->pil_context_draw, cmd->pil_sample_budget / 2);
         (*link)->unrouted = true;
      }
      return success;
   }
   /* Profiling ends here without a result; the application's commands stay valid. */
   if (cmd->pil_context_active)
      stop_context(cmd, *link);
   const bool missing_barrier = (*link)->source != nullptr;
   erase(cmd->device, link);
   return valid && !missing_barrier ? success : unavailable;
}

void
tu_pil_cancel_command(tu_cmd_buffer *cmd)
{
   auto *state = cmd->device->pil_scope;
   std::lock_guard<std::mutex> guard(state->lock);
   if (cmd->pil_context_bo) {
      tu_bo_finish(cmd->device, cmd->pil_context_bo);
      cmd->pil_context_bo = nullptr;
      cmd->pil_context_active = false;
      assert(state->recordings > 0);
      if (!--state->recordings && !state->enabled)
         release_leases(cmd->device);
   }
   for (auto **link = &state->bindings; *link; link = &(*link)->next) {
      if ((*link)->kind == scope_kind::command && (*link)->target == cmd) {
         /* A fence waiter may reset this primary before the submit thread
          * has published its timestamp. Keep the pinned binding alive and
          * stop using the Vulkan command buffer immediately. */
         if ((*link)->preparing) {
            cmd->pil_draw_slots = nullptr;
            (*link)->draws.buffer = VK_NULL_HANDLE;
            (*link)->target = nullptr;
            (*link)->recorded = false;
            return;
         }
         erase(cmd->device, link);
         return;
      }
   }
}

/* Keep both marker CBs and the atlas until PI 88 consumes the completed queue
 * interval. Submit directly to this ICD, with a private fence for each endpoint. */
/* Retain one kernel-generated KGSL profiling sample per real submission.
 * The v33 type-4 record stores the five 64-bit KGSL timing fields verbatim. */
static tu_bo *
make_submit_clock(tu_device *dev, vk_object_base *parent)
{
   tu_bo *clock = nullptr;
   if (tu_bo_init_new(dev, parent, &clock, 4096, TU_BO_ALLOC_INTERNAL_RESOURCE,
                      "PIL submission timing") != VK_SUCCESS)
      return nullptr;
   if (tu_bo_map(dev, clock, nullptr) != VK_SUCCESS) {
      tu_bo_finish(dev, clock);
      return nullptr;
   }
   memset(clock->map, 0, 40);
   tu_bo_sync_cache(dev, clock, 0, 40, TU_MEM_SYNC_CACHE_TO_GPU);
   return clock;
}

static VkResult
write_submit_prefix(tu_device *dev, tu_bo *dst, tu_bo *clock, uint32_t submit_id)
{
   if (!clock)
      return VK_ERROR_FEATURE_NOT_PRESENT;
   tu_bo_sync_cache(dev, clock, 0, 40, TU_MEM_SYNC_CACHE_FROM_GPU);
   uint64_t timing[5];
   memcpy(timing, clock->map, sizeof(timing));
   if (!timing[2] || !timing[3] || !timing[4])
      return VK_ERROR_UNKNOWN;
   uint32_t prefix[24] = {5, 4};
   memcpy(prefix + 2, timing, sizeof(timing));
   prefix[12] = 5;
   prefix[13] = 6;
   prefix[14] = submit_id;
   prefix[15] = 33;
   prefix[17] = 1;
   memcpy(dst->map, prefix, sizeof(prefix));
   return VK_SUCCESS;
}

struct queue_capture {
   tu_device *device;
   tu_bo *clock;
   uint32_t submit_id;
   VkCommandPool pool;
   VkCommandBuffer commands[2];
   VkFence fences[2];
   unsigned submitted;
   tu_bo *atlas;
   tu_scope_submission *slot;
};

static VkResult
queue_capture_ready(void *opaque, VkBool32 wait)
{
   auto *capture = static_cast<queue_capture *>(opaque);
   if (!capture->submitted)
      return VK_NOT_READY;
   auto &vk = capture->device->vk.dispatch_table;
   VkDevice dev = tu_device_to_handle(capture->device);
   VkFence fence = capture->fences[capture->submitted - 1];
   return wait ? vk.WaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX) : vk.GetFenceStatus(dev, fence);
}

static VkResult
queue_capture_prefix(void *opaque)
{
   auto *capture = static_cast<queue_capture *>(opaque);
   return write_submit_prefix(capture->device, capture->atlas, capture->clock, capture->submit_id);
}

static void
free_queue_capture(void *opaque)
{
   auto *capture = static_cast<queue_capture *>(opaque);
   auto &vk = capture->device->vk.dispatch_table;
   VkDevice dev = tu_device_to_handle(capture->device);
   if (capture->submitted)
      queue_capture_ready(capture, VK_TRUE);
   for (VkFence fence : capture->fences)
      if (fence)
         vk.DestroyFence(dev, fence, nullptr);
   if (capture->pool)
      vk.DestroyCommandPool(dev, capture->pool, nullptr);
   if (capture->clock)
      tu_bo_finish(capture->device, capture->clock);
   if (capture->atlas)
      tu_bo_finish(capture->device, capture->atlas);
   delete capture;
}

static void
discard_queue_capture(scope_binding *item)
{
   queue_capture *capture = item->queue_capture_state;
   item->queue_capture_state = nullptr;
   if (capture->slot)
      tu_scope_cancel(item->monitor, capture->slot);
   else
      free_queue_capture(capture);
}

static VkResult
submit_queue_marker(tu_queue *queue, queue_capture *capture, unsigned index)
{
   const VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &capture->commands[index],
   };
   VkResult rc = queue->device->vk.dispatch_table.QueueSubmit(
      tu_queue_to_handle(queue), 1, &submit, capture->fences[index]);
   if (rc == VK_SUCCESS)
      capture->submitted = index + 1;
   return rc;
}

static VkResult
prepare_queue_capture(tu_queue *queue, scope_binding *item)
{
   auto *dev = queue->device;
   VkDevice handle = tu_device_to_handle(dev);
   auto &vk = dev->vk.dispatch_table;
   auto *capture = new (std::nothrow) queue_capture{};
   if (!capture)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   item->queue_capture_state = capture;
   capture->device = dev;
   VkResult rc = allocate_context(dev, &queue->vk.base, item);
   if (rc != VK_SUCCESS)
      return rc;
   capture->atlas = tu_bo_get_ref(item->source);
   capture->clock = make_submit_clock(dev, &queue->vk.base);
   if (!capture->clock)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   const VkCommandPoolCreateInfo pool = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
      .queueFamilyIndex = queue->vk.queue_family_index,
   };
   rc = vk.CreateCommandPool(handle, &pool, nullptr, &capture->pool);
   if (rc != VK_SUCCESS)
      return rc;
   const VkCommandBufferAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = capture->pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 2,
   };
   rc = vk.AllocateCommandBuffers(handle, &alloc, capture->commands);
   if (rc != VK_SUCCESS)
      return rc;
   for (VkCommandBuffer cmd : capture->commands)
      tu_cmd_buffer_from_handle(cmd)->pil_queue_marker = true;
   tu_cmd_buffer_from_handle(capture->commands[0])->pil_queue_clock = capture->clock;
   tu_cmd_buffer_from_handle(capture->commands[0])->pil_queue_submit_id = &capture->submit_id;
   const VkCommandBufferBeginInfo begin_info = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                                .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
   const VkFenceCreateInfo fence = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
   for (unsigned i = 0; i < 2; ++i) {
      auto cmd = capture->commands[i];
      rc = vk.CreateFence(handle, &fence, nullptr, &capture->fences[i]);
      if (rc == VK_SUCCESS)
         rc = vk.BeginCommandBuffer(cmd, &begin_info);
      if (rc == VK_SUCCESS)
         rc = scope_context_boundary(tu_cmd_buffer_from_handle(cmd), item, false, i == 1);
      if (rc == VK_SUCCESS)
         rc = scope_context_boundary(tu_cmd_buffer_from_handle(cmd), item, true);
      if (rc == VK_SUCCESS)
         rc = vk.EndCommandBuffer(cmd);
      if (rc != VK_SUCCESS)
         return rc;
   }
   const tu_scope_native native = {capture, queue_capture_ready, free_queue_capture, nullptr, queue_capture_prefix};
   capture->slot = tu_scope_prepare_native(item->monitor, capture->atlas->map, item->size,
                                            &native, &item->layout);
   if (!capture->slot)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   return submit_queue_marker(queue, capture, 0);
}

static uint32_t VKAPI_CALL
queue_begin(VkQueue handle, tu_scope_monitor *monitor)
{
   VK_FROM_HANDLE(tu_queue, queue, handle);
   if (!queue || queue->type != TU_QUEUE_GFX || (queue->vk.flags & VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT))
      return invalid;
   auto *dev = queue->device;
   uint32_t status = begin(dev, scope_kind::queue, queue, monitor);
   if (status != success)
      return status;
   auto *state = dev->pil_scope;
   std::unique_lock<std::mutex> guard(state->lock);
   if (!state->sdk)
      return success;
   auto *item = *find(state, monitor);
   item->preparing++;
   guard.unlock();
   VkResult rc = prepare_queue_capture(queue, item);
   guard.lock();
   item->preparing--;
   if (rc != VK_SUCCESS)
      erase(dev, find(state, monitor));
   return rc == VK_SUCCESS ? success : unavailable;
}

static uint32_t VKAPI_CALL
queue_end(VkQueue handle, tu_scope_monitor *monitor, VkFence submission)
{
   VK_FROM_HANDLE(tu_queue, queue, handle);
   VK_FROM_HANDLE(vk_fence, fence, submission);
   if (!queue || !queue->device->pil_scope || (fence && fence->base.device != &queue->device->vk))
      return invalid;
   auto *dev = queue->device;
   auto *state = dev->pil_scope;
   std::unique_lock<std::mutex> guard(state->lock);
   auto *item = *find(state, monitor);
   if (!item || item->target != queue || item->kind != scope_kind::queue || item->completion || item->ending)
      return invalid;
   if (item->preparing)
      return unavailable;
   if (item->queue_capture_state) {
      auto *capture = item->queue_capture_state;
      item->preparing++;
      guard.unlock();
      VkResult rc = submit_queue_marker(queue, capture, 1);
      guard.lock();
      item->preparing--;
      if (rc == VK_SUCCESS) {
         rc = tu_scope_commit(monitor, capture->slot);
         if (rc == VK_SUCCESS)
            item->queue_capture_state = nullptr;
      }
      erase(dev, find(state, monitor));
      return rc == VK_SUCCESS ? success : unavailable;
   }
   VkDevice device = tu_device_to_handle(dev);
   const VkFenceCreateInfo info = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
   VkFence own;
   auto &vk = dev->vk.dispatch_table;
   if (vk.CreateFence(device, &info, nullptr, &own) != VK_SUCCESS)
      return unavailable;
   item->ending = true;
   guard.unlock();
   /* Called after the application's submit, under Vulkan queue external synchronization. */
   VkResult rc = vk.QueueSubmit(handle, 0, nullptr, own);
   guard.lock();
   item->ending = false;
   if (rc != VK_SUCCESS) {
      vk.DestroyFence(device, own, nullptr);
      return unavailable;
   }
   item->completion = own;
   return success;
}

static VkResult
poll_queue(VkQueue handle, tu_scope_monitor *monitor)
{
   VK_FROM_HANDLE(tu_queue, queue, handle);
   if (!queue || !queue->device->pil_scope)
      return VK_ERROR_INITIALIZATION_FAILED;
   auto *dev = queue->device;
   std::lock_guard<std::mutex> guard(dev->pil_scope->lock);
   auto **link = find(dev->pil_scope, monitor);
   if (!*link || (*link)->kind != scope_kind::queue || (*link)->target != queue)
      return VK_ERROR_INITIALIZATION_FAILED;
   VkResult rc = completed(dev, *link);
   if (rc == VK_SUCCESS || rc == VK_ERROR_DEVICE_LOST)
      erase(dev, link);
   return rc;
}

static VkResult
emit_phase_marker(tu_cmd_buffer *cmd, tu_buffer *dst, VkDeviceSize offset, uint32_t tag)
{
   /* Flush once outside the predicates. Dropping a cache dependency when
    * the GPU skips one phase would affect commands after the marker. */
   auto *cache = &cmd->state.renderpass_cache;
   TU_CALLX(cmd->device, tu_flush_for_access)(cache, TU_ACCESS_NONE, TU_ACCESS_SYSMEM_WRITE);
   if (cache->flush_bits)
      cache->flush_bits |= TU_CMD_FLAG_WAIT_FOR_IDLE;
   TU_CALLX(cmd->device, tu_emit_cache_flush_renderpass)(cmd);

   const unsigned modes[] = {CP_COND_REG_EXEC_0_GMEM | CP_COND_REG_EXEC_0_SYSMEM,
                             CP_COND_REG_EXEC_0_BINNING};
   auto *cs = &cmd->draw_cs;
   for (unsigned i = 0; i < ARRAY_SIZE(modes); i++) {
      tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(RENDER_MODE) | modes[i]);
      tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 3);
      tu_cs_emit_qw(cs, vk_buffer_address(&dst->vk, offset + 4 * i));
      tu_cs_emit(cs, tag);
      tu_cond_exec_end(cs);
   }
   TU_CALLX(cmd->device, tu_flush_for_access)(cache, TU_ACCESS_CP_WRITE, TU_ACCESS_NONE);
   return tu_cs_get_status(&cmd->draw_cs);
}

static VkResult
phase_marker(VkCommandBuffer command, tu_scope_monitor *monitor, VkBuffer buffer,
             VkDeviceSize offset, uint32_t tag)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, command);
   VK_FROM_HANDLE(tu_buffer, dst, buffer);
   if (!recording(cmd) || !cmd->state.pass || !cmd->device->pil_scope || !dst ||
       dst->vk.base.device != &cmd->device->vk || !(dst->vk.usage & VK_BUFFER_USAGE_TRANSFER_DST_BIT) ||
       (dst->vk.create_flags & (VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_PROTECTED_BIT)) ||
       !dst->bo || (offset & 3) || offset > dst->vk.size || dst->vk.size - offset < 8)
      return VK_ERROR_INITIALIZATION_FAILED;
   auto *state = cmd->device->pil_scope;
   std::lock_guard<std::mutex> guard(state->lock);
   auto *item = *find(state, monitor);
   if (!item || item->target != cmd || item->kind != scope_kind::command)
      return VK_ERROR_INITIALIZATION_FAILED;
   return emit_phase_marker(cmd, dst, offset, tag);
}

static VkResult
arm_draw_slots(VkCommandBuffer command, tu_scope_monitor *monitor, VkBuffer buffer,
               VkDeviceSize offset, uint32_t count)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, command);
   VK_FROM_HANDLE(tu_buffer, dst, buffer);
   if (!recording(cmd) || !cmd->device->pil_scope || !dst || !dst->bo ||
       dst->vk.base.device != &cmd->device->vk || !(dst->vk.usage & VK_BUFFER_USAGE_TRANSFER_DST_BIT) ||
       (dst->vk.create_flags & (VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_PROTECTED_BIT)) ||
       (offset & 3) || !count || count > UINT32_MAX / 2 ||
       offset > dst->vk.size || count > (dst->vk.size - offset) / 16)
      return VK_ERROR_INITIALIZATION_FAILED;

   auto *state = cmd->device->pil_scope;
   std::lock_guard<std::mutex> guard(state->lock);
   auto *item = *find(state, monitor);
   if (!item || item->kind != scope_kind::command || item->target != cmd || cmd->pil_draw_slots)
      return VK_ERROR_INITIALIZATION_FAILED;
   item->draws = {buffer, offset, count, 0, false, 0};
   cmd->pil_draw_slots = &item->draws;
   return VK_SUCCESS;
}

static VkResult
arm_cursors(VkCommandBuffer handle, tu_scope_monitor *monitor, VkBuffer buffer, VkDeviceSize offset)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, handle);
   VK_FROM_HANDLE(tu_buffer, dst, buffer);
   if (!recording(cmd) || !cmd->device->pil_scope || !dst ||
       dst->vk.base.device != &cmd->device->vk || !(dst->vk.usage & VK_BUFFER_USAGE_TRANSFER_DST_BIT) ||
       (dst->vk.create_flags & (VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_PROTECTED_BIT)) ||
       !dst->bo || (offset & 3) || offset > dst->vk.size)
      return VK_ERROR_INITIALIZATION_FAILED;
   if (!has_pil_scope_layout(cmd->device) ||
       cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT))
      return VK_ERROR_FEATURE_NOT_PRESENT;

   auto *state = cmd->device->pil_scope;
   std::lock_guard<std::mutex> guard(state->lock);
   auto *item = *find(state, monitor);
   if (!item || item->kind != scope_kind::command || item->target != cmd || cmd->pil_draw_slots != &item->draws ||
       item->draws.ordinal || item->draws.cursor_iova)
      return VK_ERROR_INITIALIZATION_FAILED;
   auto &slots = item->draws;
   const VkDeviceSize size = VkDeviceSize(slots.count) * 32;
   if (size > dst->vk.size - offset)
      return VK_ERROR_INITIALIZATION_FAILED;
   const uint64_t addr = vk_buffer_address(&dst->vk, offset);
   const uint64_t markers = vk_buffer_address(&tu_buffer_from_handle(slots.buffer)->vk, slots.offset);
   if (addr < markers + VkDeviceSize(slots.count) * 16 && markers < addr + size)
      return VK_ERROR_INITIALIZATION_FAILED;
   slots.cursor_iova = addr;
   return VK_SUCCESS;
}

/* A830 SQE scope operation 8 waits for pending writes and stores the
 * executing pipe's 32-bit LOPC cursor to its provided GPU address. Render
 * mode and CP thread are independent, especially with serial binning. */
static void
save_draw_cursors(tu_cs *cs, uint64_t addr)
{
   const unsigned modes[] = {CP_COND_REG_EXEC_0_GMEM | CP_COND_REG_EXEC_0_SYSMEM,
                             CP_COND_REG_EXEC_0_BINNING};
   const unsigned pipes[] = {CP_COND_REG_EXEC_0_BR, CP_COND_REG_EXEC_0_BV};
   for (unsigned mode = 0; mode < ARRAY_SIZE(modes); ++mode) {
      tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(RENDER_MODE) | modes[mode]);
      for (unsigned pipe = 0; pipe < ARRAY_SIZE(pipes); ++pipe) {
         tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) | pipes[pipe]);
         tu_cs_emit_pkt7(cs, CP_SCOPE_CNTL, 3);
         tu_cs_emit(cs, a830_save_cursor);
         tu_cs_emit_qw(cs, addr + 4 * (2 * mode + pipe));
         tu_cond_exec_end(cs);
      }
      tu_cond_exec_end(cs);
   }
}

void
tu_pil_draw_boundary(tu_cmd_buffer *cmd, bool end)
{
   // Vulkan externally synchronizes command-buffer recording and resetting.
   if (cmd->pil_context_active && !cmd->pil_stages && cmd->state.pass) {
      // Distinct private marker for each draw boundary in each render mode.
      // Physical BR can also execute binning. Keep the mode in the marker ID.
      if (cmd->pil_context_draw >= 0x10000) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_TOO_MANY_OBJECTS);
         return;
      }
      // Stop sampling before the draws fill the record ring, see
      // pil_sample_budget. The draws keep their numbers.
      const bool full = 2ull * (cmd->pil_context_draw + 1) > cmd->pil_sample_budget;
      if (full && !cmd->pil_ring_full)
         stop_scope_triggers(cmd, &cmd->draw_cs);
      cmd->pil_ring_full |= full;
      VkResult rc = full ? VK_SUCCESS : tu_cs_reserve_space(&cmd->draw_cs, cmd->pil_raw ? 384 : 256);
      if (rc != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, rc);
         return;
      }
      if (!full && cmd->pil_serialize_draws)
         tu_cs_emit_wfi(&cmd->draw_cs);
      if (!full && !end)
         restart_stopped_scope(cmd, &cmd->draw_cs);
      const uint32_t modes[] = {CP_COND_REG_EXEC_0_GMEM | CP_COND_REG_EXEC_0_SYSMEM,
                                CP_COND_REG_EXEC_0_BINNING};
      for (unsigned phase = 0; !full && phase < ARRAY_SIZE(modes); phase++) {
         tu_cond_exec_start(&cmd->draw_cs, CP_COND_REG_EXEC_0_MODE(RENDER_MODE) | modes[phase]);
         if (!end && cmd->pil_context_draw == 0) {
            for (unsigned pipe = 0; pipe < 2; pipe++) {
               auto *cs = &cmd->draw_cs;
               tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) |
                                  (pipe ? CP_COND_REG_EXEC_0_BV : CP_COND_REG_EXEC_0_BR));
               const uint64_t check = cmd->pil_context_bo->iova + 192 + 16 * (2 * phase + pipe);
               const uint64_t data = cmd->pil_context_bo->iova + cmd->pil_ring_offset[pipe];
               match_config(cs, pipe ? 0x747 : 0x744, uint32_t(data), check);
               match_config(cs, 0x7d5, 0x4010, check + 4);
               store_word(cs, check + 8, 1);
               tu_cond_exec_end(cs);
            }
         }
         if (cmd->pil_sdk_draws) {
            // PIL's Vulkan decoder splits the draw mailbox into stage[31:27],
            // draw operation[26:22] and command-local draw ordinal[21:0].
            // Its metrics builder pairs Begin (3) with Draw (1).
            const uint32_t stage = phase ? 1 : 3;
            if (cmd->pil_raw && cmd->pil_raw->count) {
               if (!cmd->state.rp.pil_first_raw_draw)
                  cmd->state.rp.pil_first_raw_draw = cmd->pil_context_draw + 1;
               const uint32_t tag = (stage << 27) | ((end ? 1u : 3u) << 22) |
                                    (cmd->pil_context_draw + 1);
               snapshot_lanes(cmd, &cmd->draw_cs, tag);
            }
            if (!end) {
               // The profiling layer increments its recorded draw ID before
               // associating a post-draw label. Zero precedes the first draw.
               const uint32_t id = (stage << 27) | (cmd->pil_context_draw + 1);
               scope_marker(&cmd->draw_cs, id | (3u << 22), 2);
               // A830 samples the mailbox at draw completion. Set it before
               // the draw so that the end values are paired with its baseline.
               scope_mailbox(&cmd->draw_cs, id | (1u << 22), 2);
            }
         } else {
            scope_marker(&cmd->draw_cs, 4 * cmd->pil_context_draw + 2 * phase + end, 1);
         }
         tu_cond_exec_end(&cmd->draw_cs);
      }
      if (end)
         cmd->pil_context_draw++;
   }
   auto *slots = cmd->pil_draw_slots;
   if (!slots || slots->failed)
      return;
   if (slots->ordinal == slots->count || !cmd->state.pass) {
      slots->failed = true;
      return;
   }
   const VkDeviceSize offset = slots->offset + VkDeviceSize(slots->ordinal) * 16 + (end ? 8 : 0);
   const uint32_t tag = 2 * slots->ordinal + (end ? 2 : 1);
   slots->failed = emit_phase_marker(cmd, tu_buffer_from_handle(slots->buffer), offset, tag) != VK_SUCCESS;
   if (slots->cursor_iova && !slots->failed) {
      save_draw_cursors(&cmd->draw_cs, slots->cursor_iova + VkDeviceSize(slots->ordinal) * 32 +
                                         (end ? 16 : 0));
      slots->failed = tu_cs_get_status(&cmd->draw_cs) != VK_SUCCESS;
   }
   if (end)
      slots->ordinal++;
}

// PIL queries these before enabling a trace. The v33 layout describes packet
// lengths in dwords. The layer appends two fields to the 48-byte revision.
static uint32_t VKAPI_CALL
scope_version(uint32_t *version)
{
   if (!version)
      return invalid;
   *version = 33;
   return success;
}

static uint32_t VKAPI_CALL
scope_info(uint32_t size, uint32_t *out)
{
   static constexpr uint32_t info[] = {48, 33, 2, 2, 2, 18, 10, 12, 2, 2, 2, 2};
   if (!out || size < sizeof(info))
      return invalid;
   memcpy(out, info, sizeof(info));
   return success;
}

// Keep the ABI wrappers together so tracing the public protocol never affects
// the private diagnostics. Pointer values only correlate objects in this process.
template<unsigned id, typename... Args>
static void
trace_pi(uint32_t rc, Args... args)
{
   static std::atomic<unsigned> count{0};
   if (count.fetch_add(1, std::memory_order_relaxed) < 20)
      mesa_logi("PIL PI %u rc=%d target=%p monitor=%p", id, (int)rc, args...);
}
template<unsigned id>
static uint32_t VKAPI_CALL
sdk_command(VkCommandBuffer cb, tu_scope_monitor *monitor)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, cb);
   // CollectOneCmdMonitor re-arms an executable primary after reading. Its
   // recorded begin/end packets are reusable; each submission already creates
   // a new FIFO slot. Never append packets to a finished command buffer.
   if (cmd && cmd->device->pil_scope && !recording(cmd)) {
      auto *state = cmd->device->pil_scope;
      std::lock_guard<std::mutex> guard(state->lock);
      auto *binding = *find(state, monitor);
      if (state->enabled && state->sdk && binding && binding->kind == scope_kind::command &&
          binding->target == cmd && binding->recorded && binding->source) {
         trace_pi<id>(success, cb, monitor);
         return success;
      }
      trace_pi<id>(invalid, cb, monitor);
      return invalid;
   }
   auto rc = id == 84 ? command_begin(cb, monitor) : command_end(cb, monitor);
   trace_pi<id>(rc, cb, monitor);
   return rc;
}
static uint32_t VKAPI_CALL
sdk_queue_begin(VkQueue queue, tu_scope_monitor *monitor)
{
   uint32_t rc = queue_begin(queue, monitor);
   trace_pi<86>(rc, queue, monitor);
   return rc;
}
static uint32_t VKAPI_CALL
sdk_queue_end(VkQueue queue, tu_scope_monitor *monitor, VkFence fence)
{
   uint32_t rc = queue_end(queue, monitor, fence);
   trace_pi<87>(rc, queue, monitor);
   return rc;
}
static uint32_t VKAPI_CALL
sdk_read(tu_scope_monitor *monitor, size_t *size, void *data)
{
   uint32_t rc = tu_pil_get_v33(monitor, size, data);
   static std::atomic<unsigned> dumps{0};
   const char *dir = os_get_option("TU_PIL_DUMP");
   if (dir && *dir && data && size && *size && rc == success) {
      const unsigned n = dumps.fetch_add(1, std::memory_order_relaxed);
      if (n < 256) {
         char path[256];
         snprintf(path, sizeof(path), "%s/v33-%d-%03u.bin", dir, (int)getpid(), n);
         if (FILE *f = fopen(path, "wb")) {
            fwrite(data, 1, *size, f);
            fclose(f);
         }
      }
   }
   static std::atomic<unsigned> count{0};
   if (size && count.fetch_add(1, std::memory_order_relaxed) < 96)
      mesa_logi("PIL PI 88 monitor=%p copying=%u bytes=%zu rc=%u", monitor, !!data, *size, rc);
   return rc;
}

static void VKAPI_CALL
sdk_set_power_control(VkQueue handle, uint32_t dcvs)
{
   VK_FROM_HANDLE(tu_queue, queue, handle);
   if (!queue || queue->type != TU_QUEUE_GFX || dcvs > 1)
      return;
   auto *dev = queue->device;
   if (!dev->pil_scope || !dev->instance->knl->pil_queue_power_vote)
      return;
   const bool fixed = !dcvs;
   pthread_mutex_lock(&dev->submit_mutex);
   if (queue->pil_power_vote != fixed) {
      int rc = dev->instance->knl->pil_queue_power_vote(queue, fixed);
      if (!rc)
         queue->pil_power_vote = fixed;
      else
         mesa_logw("PIL queue power vote failed: %d", rc);
   }
   pthread_mutex_unlock(&dev->submit_mutex);
}

PFN_vkVoidFunction
tu_pil_scope_function(uint32_t id, bool diagnostic)
{
   // The public ABI arms the writer automatically; diagnostic clients arm it explicitly.
   switch (id) {
   case 66: return diagnostic ? nullptr : (PFN_vkVoidFunction)sdk_set_power_control;
   case 80: return diagnostic ? (PFN_vkVoidFunction)enable<false> : (PFN_vkVoidFunction)enable<true>;
   case 81: return (PFN_vkVoidFunction)disable;
   case 84: return diagnostic ? (PFN_vkVoidFunction)command_begin : (PFN_vkVoidFunction)sdk_command<84>;
   case 85: return diagnostic ? (PFN_vkVoidFunction)command_end : (PFN_vkVoidFunction)sdk_command<85>;
   case 86: return diagnostic ? (PFN_vkVoidFunction)queue_begin : (PFN_vkVoidFunction)sdk_queue_begin;
   case 87: return diagnostic ? (PFN_vkVoidFunction)queue_end : (PFN_vkVoidFunction)sdk_queue_end;
   case 88: return diagnostic ? tu_pil_resolve_readback(id) : (PFN_vkVoidFunction)sdk_read;
   case 89: return (PFN_vkVoidFunction)scope_version;
   case 91: return (PFN_vkVoidFunction)scope_info;
   case 92: return diagnostic ? (PFN_vkVoidFunction)reserve_lopc_lanes<false> :
                                (PFN_vkVoidFunction)reserve_lopc_lanes<true>;
   default: return nullptr;
   }
}

static PFN_vkVoidFunction VKAPI_CALL
diagnostic_function(uint32_t id)
{
   return tu_pil_scope_function(id, true);
}

static VkResult
bind_streams(VkCommandBuffer handle, tu_scope_monitor *monitor, VkBuffer buffer,
             VkDeviceSize offset, VkDeviceSize size, const tu_lopc_layout *streams)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, handle);
   VK_FROM_HANDLE(tu_buffer, src, buffer);
   if (!recording(cmd) || !cmd->device->pil_scope || !streams || streams->lanes || streams->lane_count ||
       !src || src->vk.base.device != &cmd->device->vk ||
       !(src->vk.usage & VK_BUFFER_USAGE_TRANSFER_SRC_BIT) ||
       (src->vk.create_flags & (VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_PROTECTED_BIT)) ||
       !src->bo || !size || size > UINT32_MAX || ((offset | size) & 3) ||
       offset > src->vk.size || size > src->vk.size - offset)
      return VK_ERROR_INITIALIZATION_FAILED;
   // A recorded source is writable by each execution. Its Vulkan lifetime and
   // synchronization rules exclude overlapping writers until per-execution
   // hardware stream addresses are selected by the preamble.
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT))
      return VK_ERROR_FEATURE_NOT_PRESENT;
   auto *state = cmd->device->pil_scope;
   std::lock_guard<std::mutex> guard(state->lock);
   auto *item = *find(state, monitor);
   if (!state->enabled || !item || item->target != cmd || item->source || item->recorded)
      return VK_ERROR_INITIALIZATION_FAILED;
   tu_lopc_layout layout = *streams;
   item->lane_count = state_lanes(state, item->lanes);
   scope_config(state, item->config);
   item->batch = scope_batch();
   item->generation = state->generation;
   item->unsampled_bv = false;
   item->unrouted = state->mixed_sample_points;
   for (unsigned i = 0; i < state->counter_count; i++) {
      item->unsampled_bv |= state->counters[i].unsampled;
      item->unrouted |= state->counters[i].unrouted;
   }
   layout.lanes = item->lanes;
   layout.lane_count = item->lane_count;
   if (!tu_scope_lopc_layout_fits(&layout, size))
      return VK_ERROR_INITIALIZATION_FAILED;
   item->layout = layout;
   item->source = tu_bo_get_ref(src->bo);
   item->source_iova = vk_buffer_address(&src->vk, offset);
   item->size = size;
   item->writable = (src->vk.usage & VK_BUFFER_USAGE_TRANSFER_DST_BIT) != 0;
   return VK_SUCCESS;
}

static VkResult
encode_writer(const scope_binding *item, uint64_t ring_iova, uint64_t context_iova,
              tu_pil_writer_program *out)
{
   struct range { uint64_t start, end; };
   range regions[5] = {{item->layout.metadata_offset, item->layout.metadata_offset + 96}};
   tu_pil_writer_program program{};
   for (unsigned i = 0; i < 2; i++) {
      const auto &stream = item->layout.streams[i];
      const uint64_t data = ring_iova + stream.payload_offset;
      const uint64_t cursor = ring_iova + stream.status_offset + 8;
      const uint64_t saved = context_iova + 4*i;
      if (!stream.capacity_records || (data & 15) || (cursor & 3))
         return VK_ERROR_INITIALIZATION_FAILED;
      regions[1 + 2*i] = {stream.status_offset, stream.status_offset + 12};
      regions[2 + 2*i] = {stream.payload_offset,
                          stream.payload_offset + uint64_t(stream.capacity_records) * 16};
      // The A830 base and inclusive last index are consecutive registers.
      const uint32_t base = i ? __DBGC_CFG_GBIF_BV_PERF_CNTR_BASE<A8XX>({}).reg :
                                __DBGC_CFG_GBIF_BR_PERF_CNTR_BASE<A8XX>({}).reg;
      const uint32_t pointer = i ? DBGC_GBIF_BV_PERF_CNTR_WRITE_POINTER(A8XX).reg :
                                   DBGC_GBIF_BR_PERF_CNTR_WRITE_POINTER(A8XX).reg;
      auto &packets = program.stream[i];
      const uint32_t scope1 = pm4_pkt7_hdr(CP_SCOPE_CNTL, 1);
      const uint32_t scope3 = pm4_pkt7_hdr(CP_SCOPE_CNTL, 3);
      const uint32_t control = DBGC_PERF_COUNTER_SCOPING_CMD_US(A8XX).reg;
      const uint32_t control2 = DBGC_PERF_COUNTER_SCOPING_CMD_S(A8XX).reg;
      packets = {{pm4_pkt4_hdr(base, 3), uint32_t(data), uint32_t(data >> 32),
                  stream.capacity_records - 1, pm4_pkt4_hdr(pointer, 1), 0,
                  pm4_pkt7_hdr(CP_WAIT_FOR_ME, 0)},
                 {scope1, a830_sample},
                 {scope1, a830_drain, scope3, a830_save_cursor, uint32_t(cursor), uint32_t(cursor >> 32)},
                 {scope3, a830_marker, 0x70000, 1, scope1, a830_sample},
                 {scope3, a830_marker, 0x70001, 1, scope1, a830_sample,
                  scope1, a830_drain, scope3, a830_save_cursor, uint32_t(saved), uint32_t(saved >> 32),
                  pm4_pkt4_hdr(control, 1), 1, pm4_pkt4_hdr(control2, 1), 1},
                 {scope3, 9u << 28, uint32_t(saved), uint32_t(saved >> 32)}};
   }
   for (unsigned i = 0; i < ARRAY_SIZE(regions); i++) {
      if (regions[i].end > item->size)
         return VK_ERROR_INITIALIZATION_FAILED;
      for (unsigned j = 0; j < i; j++)
         if (regions[i].start < regions[j].end && regions[j].start < regions[i].end)
            return VK_ERROR_INITIALIZATION_FAILED;
   }
   program.sp_slot_mask = item->config[0xb1];
   program.bv_sp_slot_mask = item->config[0xc9];
   if (out)
      *out = program;
   return VK_SUCCESS;
}

static VkResult
arm_writer(VkCommandBuffer handle, tu_scope_monitor *monitor)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, handle);
   if (!recording(cmd) || !cmd->device->pil_scope)
      return VK_ERROR_INITIALIZATION_FAILED;
   if (!has_pil_scope_layout(cmd->device))
      return VK_ERROR_FEATURE_NOT_PRESENT;
   auto *state = cmd->device->pil_scope;
   std::lock_guard<std::mutex> guard(state->lock);
   auto *item = *find(state, monitor);
   if (!state->enabled || !item || item->target != cmd || item->kind != scope_kind::command ||
       item->writer_armed || !item->source || !item->writable || item->layout.stream_count != 2)
      return VK_ERROR_INITIALIZATION_FAILED;

   // Check the relative layout now. Actual GPU addresses are allocated at submit.
   VkResult result = encode_writer(item, 0, 0, nullptr);
   if (result == VK_SUCCESS)
      item->writer_armed = true;
   return result;
}

struct tu_pil_execution {
   tu_pil_raw_capture raw;
   bool raw_packed;
   tu_queue *queue;
   /* Only valid until tu_pil_finish_executions(): a reused monitor or a
    * reset command buffer may erase the binding before the profiling layer
    * reads the result. What the readers need is copied below. */
   scope_binding *recording;
   size_t saved;
   tu_lopc_layout layout;
   bool unrouted, unsampled_bv;
   uint32_t rows;
   tu_scope_submission *slot;
   tu_pil_execution *next;
   tu_bo *source;
   tu_bo *bo;
   tu_cs cs;
   tu_bo *clock;
   bool sdk;
   uint32_t submit_id;
   uint32_t timestamp;
   tu_pil_writer_program *writer;
   size_t observation_offset;
   bool scoped;
};

struct pil_record {
   uint32_t lo, hi, info, time;
};

/* The SDK needs the original cluster record for each native stream. Only
 * replace its counter payload. The sequence is eight bits and cluster records
 * can arrive on either side of the mailbox. Search less than half a wrap in
 * either direction, and require exactly one record for every leased stream. */
static bool
pack_dispatch_lanes(tu_pil_execution *exec)
{
   const auto &raw = exec->raw;
   const auto &stream = exec->layout.streams[pipe_br];
   auto *base = static_cast<uint8_t *>(exec->bo->map);
   auto *records = reinterpret_cast<pil_record *>(base + stream.payload_offset);
   const unsigned count = *reinterpret_cast<uint32_t *>(base + stream.status_offset + 8);
   if (raw.overflow || count > stream.capacity_records)
      return false;
   uint8_t index[256] = {};
   for (unsigned j = 0; j < raw.dispatch_count; ++j)
      index[raw.dispatch_streams[j]] = j + 1;
   for (unsigned i = 0; i < count; ++i) {
      const auto &r = records[i];
      if ((r.time >> 28) != 2 || (r.info & 255) != 9 || r.hi != 2 ||
          (r.lo >> 27) != TU_PIL_STAGE_DISPATCH)
         continue;
      const unsigned op = (r.lo >> 22) & 31, ordinal = r.lo & 0x3fffff;
      if ((op != 3 && op != 5) || ordinal >= raw_ordinals)
         return false;
      const auto *start = reinterpret_cast<const uint32_t *>(base + raw.offset + 2 * ordinal * raw.stride());
      const auto *sample = op == 3 ? start : start + raw.stride() / 4;
      const uint32_t begin = (TU_PIL_STAGE_DISPATCH << 27) | (3u << 22) | ordinal;
      if (sample[0] != r.lo || start[0] != begin || start[1] != sample[1])
         return false;
      uint64_t seen = 0;
      constexpr unsigned radius = 120;
      for (unsigned k = i > radius ? i - radius : 0; k < count && k <= i + radius; ++k) {
         auto &v = records[k];
         if ((v.time >> 28) != 1 || (v.info >> 24) != (r.info >> 24))
            continue;
         const unsigned lane = index[(v.info >> 8) & 255];
         if (!lane)
            continue;
         const uint64_t bit = uint64_t(1) << (lane - 1);
         if (seen & bit)
            return false;
         seen |= bit;
         v.lo = sample[2 * (raw.count + lane)];
         v.hi = sample[2 * (raw.count + lane) + 1];
      }
      if (seen != (uint64_t(1) << raw.dispatch_count) - 1)
         return false;
   }
   return true;
}

/* The BR draw mailbox carries the hardware sequence and timestamp. Attach
 * the leased 64-bit values there: on A830 the CP clock record can arrive on
 * either side of the mailbox, or be absent on a culled bin. A tile marker picks
 * the retained tile's endpoint rows. Private markers never reach PIL. */
static bool
pack_raw_lanes(tu_pil_execution *exec)
{
   const auto &raw = exec->raw;
   const auto &stream = exec->layout.streams[pipe_br];
   auto *base = static_cast<uint8_t *>(exec->bo->map);
   auto *records = reinterpret_cast<pil_record *>(base + stream.payload_offset);
   auto &count = *reinterpret_cast<uint32_t *>(base + stream.status_offset + 8);
   if (raw.overflow || count > stream.capacity_records)
      return false;
   if (!count)
      return true;
   const unsigned capacity = MIN2(uint64_t(count) * (raw.count + 1), stream.capacity_records);
   auto *out = new (std::nothrow) pil_record[capacity];
   if (!out)
      return false;
   uint32_t bias = 0, written = 0;
   bool valid = true;
   for (unsigned i = 0; valid && i < count; ++i) {
      const auto &r = records[i];
      const uint32_t type = r.time >> 28;
      if (type == 2 && (r.info & 0xff) == 0 && r.hi == raw_tile_token) {
         valid = r.lo < raw_rows && bool(r.lo) != bool(bias);
         bias = r.lo;
         continue;
      }
      if (written == capacity) {
         valid = false;
         break;
      }
      out[written++] = r;
      if (type != 2 || (r.info & 0xff) != 9 || r.hi != 2)
         continue;
      const unsigned stage = r.lo >> 27, op = (r.lo >> 22) & 31;
      const unsigned end_op = stage == TU_PIL_STAGE_DISPATCH ? 5 : 1;
      if ((stage != 1 && stage != 3 && stage != TU_PIL_STAGE_DISPATCH) ||
          (op != end_op && op != 3))
         continue;
      const unsigned ordinal = r.lo & 0x3fffff;
      const uint32_t pair = 2 * ordinal + (stage == 1 ? 2 * raw_ordinals : bias);
      if (ordinal >= raw_ordinals || pair + 1 >= raw_rows || raw.count > capacity - written) {
         valid = false;
         break;
      }
      const auto *start = reinterpret_cast<const uint32_t *>(base + raw.offset + pair * raw.stride());
      const auto *end = start + raw.stride() / 4;
      const auto *sample = op == 3 ? start : end;
      const uint32_t begin_tag = (stage << 27) | (3u << 22) | ordinal;
      if (sample[0] != r.lo || (op == end_op && (start[0] != begin_tag || start[1] != end[1]))) {
         mesa_logw_once("PIL: incomplete or preempted register sample for tag %#x (row %u)", r.lo, pair);
         valid = false;
         break;
      }
      for (unsigned j = 0; j < raw.count; ++j)
         out[written++] = {sample[2 + 2 * j], sample[3 + 2 * j],
                           (r.info & 0xffff0000u) | (uint32_t(raw.streams[j]) << 8) | 8,
                           (r.time & 0x0fffffffu) | (1u << 28)};
   }
   valid &= !bias;
   if (valid) {
      memcpy(records, out, written * sizeof(*out));
      count = written;
   }
   delete[] out;
   return valid;
}

static VkResult
execution_complete(void *object, VkBool32 wait)
{
   auto *execution = static_cast<tu_pil_execution *>(object);
   VkResult rc = tu_queue_wait_fence(execution->queue, execution->timestamp, wait ? UINT64_MAX : 0);
   return rc == VK_TIMEOUT && !wait ? VK_NOT_READY : rc;
}

static VkResult
execution_prefix(void *object)
{
   auto *execution = static_cast<tu_pil_execution *>(object);
   /* Drop a result by emptying its record streams. Failing here instead
    * leaves the profiling layer to parse an unprepared blob, which crashed it. */
   bool drop = false;
   if (execution->scoped && execution->unrouted) {
      mesa_logw_once("PIL: no results for a lane set with counters that have no low-overhead route");
      drop = true;
   }
   auto *words = (uint32_t *)execution->bo->map;
   /* The end of the scope stores 1 on each pipe that executed it. */
   if (execution->scoped && execution->unsampled_bv &&
       words[(execution->saved + 32) / 4 + pipe_bv] == 1) {
      mesa_logw("PIL: dropping submission %u, its BV pipe ran with unsampled BV counters",
                execution->submit_id);
      drop = true;
   }
   /* The BR cursor counts the records the scope wrote. Compare it with the
    * estimate the ring was sized from, and drop a result whose records do not
    * fit: the earliest ones were overwritten or written past the ring. */
   if (execution->scoped && !drop && execution->rows && !execution->raw_packed) {
      const auto &stream = execution->layout.streams[pipe_br];
      const uint32_t cursor = words[(stream.status_offset + 8) / 4];
      const uint32_t samples = 2 * execution->rows;
      const uint32_t per_sample = cursor / samples;
      auto *state = execution->queue->device->pil_scope;
      uint32_t seen = state->measured_records_per_sample.load(std::memory_order_relaxed);
      while (per_sample > seen &&
             !state->measured_records_per_sample.compare_exchange_weak(seen, per_sample,
                                                                     std::memory_order_relaxed)) {
      }
      if (per_sample > seen) {
         mesa_logi("PIL: %u draws and dispatches wrote %u BR records, %u per sample; the ring holds %u",
                   execution->rows, cursor, per_sample, stream.capacity_records);
      }
      if (cursor > stream.capacity_records) {
         mesa_logw("PIL: dropping submission %u, %u BR records exceed its ring of %u",
                   execution->submit_id, cursor, stream.capacity_records);
         drop = true;
      }
   }
   if (!drop && execution->raw.active() && !execution->raw_packed) {
      drop = (execution->raw.dispatch_count && !pack_dispatch_lanes(execution)) ||
             (execution->raw.count && !pack_raw_lanes(execution));
      if (drop)
         mesa_logw("PIL: dropping submission %u with unmatched register samples", execution->submit_id);
      execution->raw_packed = !drop;
   }
   if (drop) {
      for (unsigned pipe = 0; pipe < 2; pipe++)
         words[(execution->layout.streams[pipe].status_offset + 8) / 4] = 0;
   }
   return write_submit_prefix(execution->queue->device, execution->bo, execution->clock,
                              execution->submit_id);
}

static VkResult
completed_writer(void *object, tu_pil_writer_program *out)
{
   auto *execution = static_cast<tu_pil_execution *>(object);
   if (execution->scoped) {
      const auto *words = (const uint32_t *)execution->bo->map;
      *out = {};
      for (unsigned pipe = 0; pipe < 2; pipe++) {
         out->cursor[pipe] = words[(96 + 16 * pipe + 8) / 4];
         if (words[(execution->saved + 32) / 4 + pipe] == 1)
            out->observed_pipes |= 1u << pipe;
      }
      for (unsigned pipe = 0; pipe < 2; pipe++) {
         const auto *c = words + (128 + pipe * 32) / 4;
         const auto *raw = words + execution->layout.streams[pipe].payload_offset / 4;
         mesa_logi("PIL payload ts=%u pipe=%u firstRecordChanged=%u", execution->timestamp, pipe,
                   raw[0] != 0xf1aa00c5);
         mesa_logi("PIL setup ts=%u pipe=%u baseLo/baseHi/mask/start/mode=%u/%u/%u/%u/%u",
                   execution->timestamp, pipe, c[0], c[1], c[2], c[3], c[4]);
      }
      for (unsigned j = 0; j < 4; j++) {
         const uint32_t *d = words + (192 + 16 * j) / 4;
         if (d[2] == 1)
            mesa_logi("PIL draw setup ts=%u phase=%u pipe=%u baseLo/start=%u/%u",
                      execution->timestamp, j / 2, j % 2, d[0], d[1]);
      }
      const auto *m = words + (execution->saved + 16) / 4;
      mesa_logi("PIL context ts=%u final=%u,%u observed=%x back/away BR=%u/%u BV=%u/%u",
                execution->timestamp, out->cursor[0], out->cursor[1], out->observed_pipes,
                m[0], m[1], m[2], m[3]);
      return VK_SUCCESS;
   }
   if (!execution->writer)
      return VK_ERROR_FEATURE_NOT_PRESENT;
   *out = *execution->writer;
   const auto *words = (const uint32_t *)((const uint8_t *)execution->bo->map + execution->observation_offset);
   for (unsigned pipe = 0; pipe < 2; pipe++) {
      out->cursor[pipe] = words[pipe];
      if (words[2 + pipe] == 1)
         out->observed_pipes |= 1u << pipe;
   }
   return VK_SUCCESS;
}

static void
free_execution(void *object)
{
   auto *execution = static_cast<tu_pil_execution *>(object);
   tu_cs_finish(&execution->cs);
   tu_bo_finish(execution->queue->device, execution->source);
   if (execution->bo)
      tu_bo_finish(execution->queue->device, execution->bo);
   if (execution->clock)
      tu_bo_finish(execution->queue->device, execution->clock);
   delete execution->writer;
   delete execution;
}

VkResult
tu_pil_prepare_execution(tu_queue *queue, tu_cmd_buffer *cmd,
                         tu_pil_execution **executions, tu_cs **postamble)
{
   *postamble = nullptr;
   auto *dev = queue->device;
   auto *state = dev->pil_scope;
   std::lock_guard<std::mutex> guard(state->lock);
   scope_binding *item = state->bindings;
   while (item && !(item->recorded && item->target == cmd))
      item = item->next;
   if (!item)
      return VK_SUCCESS;
   /* Recorded for a lane set that has since been replaced. */
   if (item->source && item->generation != state->generation)
      return VK_SUCCESS;

   auto *execution = new (std::nothrow) tu_pil_execution{};
   if (!execution)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   execution->queue = queue;
   execution->recording = item;
   execution->saved = item->saved;
   execution->raw = item->raw;
   execution->layout = item->layout;
   execution->layout.lanes = nullptr; /* the binding's; the slot keeps its own copy */
   execution->unrouted = item->unrouted;
   execution->unsampled_bv = item->unsampled_bv;
   execution->rows = item->rows;
   execution->scoped = cmd->pil_context_bo != nullptr;
   execution->source = tu_bo_get_ref(item->source);
   execution->sdk = state->sdk;
   if (execution->sdk) {
      execution->submit_id = dev->submit_count;
      execution->clock = queue->pil_clock_bo ? tu_bo_get_ref(queue->pil_clock_bo) :
                                              make_submit_clock(dev, &cmd->vk.base);
      queue->pil_clock_bo = execution->clock;
   }
   tu_cs_init(&execution->cs, dev, TU_CS_MODE_GROW, 16, "PIL execution postamble");
   // Retained v33 copy, fresh producer atlas, then context-save and observation words.
   const uint64_t ring_offset = align64(item->size, 64);
   const uint64_t context_offset = ring_offset * 2;
   const uint64_t allocation = item->writer_armed ? context_offset + 64 : item->size;
   VkResult rc = tu_bo_init_new(dev, &cmd->vk.base, &execution->bo, allocation,
                                TU_BO_ALLOC_INTERNAL_RESOURCE, "PIL completed streams");
   if (rc == VK_SUCCESS)
      rc = tu_bo_map(dev, execution->bo, nullptr);
   if (rc == VK_SUCCESS && item->writer_armed) {
      execution->writer = new (std::nothrow) tu_pil_writer_program{};
      if (!execution->writer) {
         rc = VK_ERROR_OUT_OF_HOST_MEMORY;
      } else {
         execution->observation_offset = context_offset + 16;
         memset((uint8_t *)execution->bo->map + context_offset, 0, 64);
         rc = encode_writer(item, execution->bo->iova + ring_offset,
                            execution->bo->iova + context_offset, execution->writer);
      }
   }
   if (rc == VK_SUCCESS) {
      auto *cs = &execution->cs;
      tu_cs_begin(cs);
      const bool threads = dev->physical_device->info->chip >= 7;
      rc = tu_cs_reserve_space(cs, item->writer_armed ? 48 : 24);
      if (rc == VK_SUCCESS) {
         /* With concurrent binning the BV pipe writes its own stream and can
          * still be running when BR reaches this point. Let both pipes land
          * their writes, then make BR wait for BV before it copies. The
          * command buffer starts in BOTH (tu_init_hw); restore that after. */
         if (threads)
            tu7_thread_control(cs, CP_SET_THREAD_BOTH);
         tu_cs_emit_wfi(cs);
         tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
         if (item->writer_armed) {
            const uint64_t obs = execution->bo->iova + execution->observation_offset;
            const uint32_t pipe_bits[] = {CP_COND_REG_EXEC_0_BR, CP_COND_REG_EXEC_0_BV};
            for (unsigned pipe = 0; pipe < ARRAY_SIZE(pipe_bits); pipe++) {
               tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) | pipe_bits[pipe]);
               tu_cs_emit_pkt7(cs, CP_SCOPE_CNTL, 3);
               tu_cs_emit(cs, a830_save_cursor);
               tu_cs_emit_qw(cs, obs + pipe*4);
               tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 3);
               tu_cs_emit_qw(cs, obs + 8 + pipe*4);
               tu_cs_emit(cs, 1);
               tu_cond_exec_end(cs);
            }
            tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
         }
         if (threads) {
            tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);
            tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
                           CP_THREAD_CONTROL_0_SYNC_THREADS);
            tu_cs_emit_wfi(cs);
         }
         tu_cs_emit_pkt7(cs, CP_MEMCPY, 5);
         tu_cs_emit(cs, item->size / 4);
         tu_cs_emit_qw(cs, item->source_iova);
         tu_cs_emit_qw(cs, execution->bo->iova);
         tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
         if (threads)
            tu7_thread_control(cs, CP_SET_THREAD_BOTH);
         tu_cs_end(cs);
         rc = tu_cs_get_status(cs);
      }
   }
   if (rc == VK_SUCCESS) {
      const tu_scope_native native = {execution, execution_complete, free_execution, completed_writer,
                                      execution->sdk ? execution_prefix : nullptr};
      tu_lopc_layout layout = item->layout;
      if (execution->sdk && cmd->pil_frame_delimiter) {
         layout.append_marker = VK_TRUE;
         mesa_logi_once("PIL packed application frame delimiter into its submitted monitor");
      }
      execution->slot = tu_scope_prepare_native(item->monitor, execution->bo->map,
                                                 item->size, &native, &layout);
      if (!execution->slot)
         rc = VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   if (rc != VK_SUCCESS) {
      free_execution(execution);
      return rc;
   }
   item->preparing++;
   execution->next = *executions;
   *executions = execution;
   *postamble = &execution->cs;
   return VK_SUCCESS;
}

void
tu_pil_finish_executions(tu_pil_execution *executions, bool submitted)
{
   tu_pil_execution *ordered = nullptr;
   while (executions) {
      auto *next = executions->next;
      executions->next = ordered;
      ordered = executions;
      executions = next;
   }
   while (ordered) {
      auto *execution = ordered;
      ordered = ordered->next;
      auto *item = execution->recording;
      auto *dev = execution->queue->device;
      std::lock_guard<std::mutex> guard(dev->pil_scope->lock);
      item->preparing--;
      if (submitted) {
         execution->timestamp = execution->queue->fence;
         if (execution->scoped) {
            item->last_queue = execution->queue;
            item->last_timestamp = execution->timestamp;
         }
         tu_scope_commit(item->monitor, execution->slot);
      } else {
         tu_scope_cancel(item->monitor, execution->slot);
      }
      if (!item->target && !item->preparing)
         erase(dev, find(dev->pil_scope, item->monitor));
   }
}

const tu_pil_scope_diagnostic *VKAPI_CALL
tu_pil_get_diagnostic(VkDevice device, uint32_t version)
{
   VK_FROM_HANDLE(tu_device, dev, device);
   static const tu_pil_scope_diagnostic api = {diagnostic_function, phase_marker, poll_queue, arm_draw_slots,
                                                counter_layout, bind_streams, arm_cursors, arm_writer, tu_scope_read_writer, arm_context};
   return dev && dev->pil_scope && version >= 1 && version <= 6 ? &api : nullptr;
}
