/* SPDX-License-Identifier: MIT */
#pragma once
#include "turnip_pil_resolver.h"

#ifdef __cplusplus
struct tu_device;
struct tu_cmd_buffer;
struct tu_pil_execution;
struct tu_queue;
struct tu_cs;
VkResult tu_pil_prepare_execution(tu_queue *queue, tu_cmd_buffer *cmd,
                                  tu_pil_execution **executions, tu_cs **postamble);
void tu_pil_finish_executions(tu_pil_execution *executions, bool submitted);
void tu_pil_init(tu_device *dev);
void tu_pil_finish(tu_device *dev);
bool tu_pil_detach_monitors(tu_device *dev, uint32_t count, tu_scope_monitor **monitors);
tu_scope_submission *tu_pil_prepare_lopc(VkDevice device, tu_scope_monitor *monitor,
                                         const tu_scope_storage *storage, const tu_lopc_layout *streams);
// Stage IDs in QGL's hardware stream (distinct from qpSurfaceStageType).
enum tu_pil_external_stage {
   TU_PIL_STAGE_BLIT = 5,
   TU_PIL_STAGE_DISPATCH = 11,
};
void tu_pil_stage_boundary(tu_cmd_buffer *cmd, tu_cs *cs, unsigned stage, bool end);
bool tu_pil_gmem_render_begin(tu_cmd_buffer *cmd, tu_cs *cs);
bool tu_pil_bin_timestamps(const tu_cmd_buffer *cmd);
void tu_pil_bin(tu_cmd_buffer *cmd, tu_cs *cs, uint32_t x, uint32_t y, VkExtent2D bins);
void tu_pil_surface(tu_cmd_buffer *cmd, tu_cs *cs, bool gmem, bool hw_binning,
                    uint32_t tiles, VkExtent2D tile_size);
void tu_pil_draw_boundary(tu_cmd_buffer *cmd, bool end);
void tu_pil_raw_tile(tu_cmd_buffer *cmd, tu_cs *cs, bool end);
void tu_pil_cancel_command(tu_cmd_buffer *cmd);
void tu_pil_abandon_command(tu_cmd_buffer *cmd);
PFN_vkVoidFunction tu_pil_scope_function(uint32_t id, bool diagnostic);
#endif

typedef uint32_t (VKAPI_PTR *tu_pi_enable)(VkDevice, uint32_t, uint32_t, const uint32_t *, const uint32_t *);
typedef uint32_t (VKAPI_PTR *tu_pi_enable_with_options)(VkDevice, uint32_t, uint32_t,
                                                     const uint32_t *, const uint32_t *, uint32_t);
typedef uint32_t (VKAPI_PTR *tu_pi_disable)(VkDevice);
typedef uint32_t (VKAPI_PTR *tu_pi_command)(VkCommandBuffer, struct tu_scope_monitor *);
typedef uint32_t (VKAPI_PTR *tu_pi_queue_begin)(VkQueue, struct tu_scope_monitor *);
typedef uint32_t (VKAPI_PTR *tu_pi_queue_end)(VkQueue, struct tu_scope_monitor *, VkFence);

/* A830 monitor packet fragments. The bind runs once per physical pipe with
 * the pipe selected by the caller. Scope setup and restoration are separate. */
struct tu_pil_stream_program {
   uint32_t bind[7];
   uint32_t sample[2];
   uint32_t retire[6];
   /* Marked event and end-monitor record sequences used by the A830 provider. */
   uint32_t marked_sample[6];
   uint32_t switch_away[16];
   uint32_t restore_cursor[4];
};
struct tu_pil_writer_program {
   struct tu_pil_stream_program stream[2];
   uint32_t sp_slot_mask, bv_sp_slot_mask;
   /* Bit per physical pipe whose submit-tail observer actually ran. */
   uint32_t observed_pipes, cursor[2];
};

struct tu_pil_scope_diagnostic {
   tu_pil_get_proc scope_function;
   /* Writes caller-provided labels to the render and bin slots actually executed.
    * The buffer is dedicated to diagnostics and remains valid through GPU completion. */
   VkResult (*phase_marker)(VkCommandBuffer, struct tu_scope_monitor *, VkBuffer, VkDeviceSize, uint32_t);
   VkResult (*queue_completion)(VkQueue, struct tu_scope_monitor *);
   /* Version 2. Arm once during recording, before any draws in the interval.
    * Each driver draw interval uses 16 bytes: begin BR/BV, then end BR/BV.
    * Multi-draw commands form one interval. Software multiview expands intervals.
    * command_end checks that exactly count intervals were recorded. */
   VkResult (*arm_draw_slots)(VkCommandBuffer, struct tu_scope_monitor *, VkBuffer,
                              VkDeviceSize offset, uint32_t count);
   VkResult (*counter_layout)(VkDevice, uint32_t *count, struct tu_pil_lane_descriptor *lanes);
   /* Bind a command-local producer buffer. Queue submission preserves the
    * two GPU streams into a private result after each execution. */
   VkResult (*bind_streams)(VkCommandBuffer, struct tu_scope_monitor *, VkBuffer, VkDeviceSize,
                            VkDeviceSize, const struct tu_lopc_layout *);
   /* Version 4. Attach a fence-readable cursor table to armed draw intervals.
    * Each boundary has four u32 slots ordered by render mode, then CP thread.
    * Skipped paths leave the caller's sentinel intact. */
   VkResult (*arm_cursors)(VkCommandBuffer, struct tu_scope_monitor *, VkBuffer, VkDeviceSize);
   /* Version 5. Allocate private BR/BV targets and context-save words on each execution.
    * read_writer peeks at the completed hardware cursor and the encoded fragments.
    * Full HW scope activation is intentionally gated on the context-restore path. */
   VkResult (*arm_writer)(VkCommandBuffer, struct tu_scope_monitor *);
   VkResult (*read_writer)(struct tu_scope_monitor *, struct tu_pil_writer_program *);
   /* Version 6. Record per-pipe user ambles and publish each final cursor
    * into the v33 stream status. The driver owns all GPU destinations. */
   VkResult (*arm_context)(VkCommandBuffer, struct tu_scope_monitor *);
};
typedef const struct tu_pil_scope_diagnostic *(VKAPI_PTR *tu_get_scope_diagnostic)(VkDevice, uint32_t);
#ifdef __cplusplus
const tu_pil_scope_diagnostic *VKAPI_CALL tu_pil_get_diagnostic(VkDevice device, uint32_t version);
#endif

/* vkGetPilLaneStatusMESA: the outcome of the last lane request (PI 80/92),
 * so that RenderDoc can split a metric group the driver cannot sample at
 * once. Private to the RenderDoc for Pico replay; requires pil_readback. */
enum tu_pil_lane_reason {
   TU_PIL_LANES_ACCEPTED = 0,
   TU_PIL_LANES_UNSUPPORTED_MODE = 1,
   TU_PIL_LANES_TOO_MANY = 2,
   TU_PIL_LANES_NO_COUNTER = 3, /* KGSL has no free counter for the lane */
   /* No A830 low-overhead route for the counter block. The request is still
    * accepted, so that the profiling layer keeps working, but every execution
    * of it is dropped; split the request. */
   TU_PIL_LANES_NO_ROUTE = 4,
   TU_PIL_LANES_BUSY = 5,       /* recordings hold a different lane set */
   /* The counter's only route samples it after work of later draws has
    * reached it (TSE front-end countables at the GRAS trigger), so a draw's
    * value would include part of the next ones. Handled like NO_ROUTE. */
   TU_PIL_LANES_LATE_SAMPLE = 6,
   /* The SP lanes are sampled both at the vertex stage and at the fragment
    * stage; their per-draw differences cover different intervals. Accepted,
    * every execution dropped; request vertex-stage and fragment-stage SP
    * counters separately. group/selector name the first vertex-stage lane. */
   TU_PIL_LANES_MIXED_SAMPLE_POINTS = 7,
};
/* The driver writes rows for compute dispatches too, not only for draws. */
#define TU_PIL_LANE_STATUS_DISPATCH_ROWS 0x1u
/* CopyBufferToImage, CopyImageToBuffer, BlitImage, ResolveImage, UpdateBuffer
 * and Clear{Color,DepthStencil}Image report a Blit stage, like CopyBuffer,
 * CopyImage and FillBuffer. Drivers without this flag emit no stage for them. */
#define TU_PIL_LANE_STATUS_TRANSFER_STAGES 0x2u
/* Mode 5 emits typed dispatch endpoints around isolated compute work,
 * including command buffers with no graphics draws. */
#define TU_PIL_LANE_STATUS_ISOLATED_DISPATCH 0x4u
struct tu_pil_lane_status {
   uint32_t version; /* 1 */
   uint32_t requests;
   uint32_t reason;
   uint32_t mode, lanes, counters;
   uint32_t group, selector; /* first lane that was refused */
   uint32_t flags;
};
typedef VkResult (VKAPI_PTR *tu_get_pil_lane_status)(VkDevice, struct tu_pil_lane_status *);
#ifdef __cplusplus
VkResult VKAPI_CALL tu_pil_get_lane_status(VkDevice device, tu_pil_lane_status *status);
VkResult VKAPI_CALL tu_pil_enable_dispatch_counters(VkDevice device);
#endif
