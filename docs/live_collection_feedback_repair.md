# Live collection diagnosis and feedback repair

16 October 2026, Asia/Singapore.

## Diagnosis from the actual machines

Inspected HIL-SERL at `dckong@10.11.18.133:10022` and PC2 at
`fnlp@172.16.0.1`. PC2's active checkout is `/home/fnlp/dev/droid-infra`.
Its deployed RTC worker differs from the newer local checkout used for the
earlier simulated integration tests. The targeted repair preserves that
deployed worker and its robot submission behavior.

The failing PC2 rollout is:

```text
evaluation_logs/openpi_rollouts/cup/2026-10-16/pending/eval__Fri_Oct_16_17:35:52_2026
```

Its `rollout_manifest.json` reports 384 control steps, 378 HDF5 rows, six
missing-observation steps, **3,118 feedback events skipped**, one upload
disconnect, and `logging_enabled=false` with an empty journal path. A skipped
event was therefore not available from the advertised retry journal.

Analysis of the HDF5 rows, performed on PC2:

| Submitted source | Rows | Valid pre-observation |
| --- | ---: | ---: |
| POLICY | 164 | 151 |
| HUMAN | 194 | 186 |
| HOLD | 20 | 18 |

Of 362 consecutive pairs within the same epoch, 18 lack a suitable post-command
observation. There are 312 adjacent motion pairs passing the inspected
pre-observation and post-command ordering checks; this is a candidate count,
not a claim that every downstream validation has been applied. No saved motion
target was outside the normalized action box at the configured 0.05 m/rad scale.
Median observation acquisition was 27.97 ms; the 95th percentile was 41.91 ms.
The median age from collection start to command was 56.55 ms. Occasional stale
or incomplete observations are real, but they do not explain losing almost all
of the demonstration.

The main problem was the feedback path. Its serial uploader sent raw camera
snapshots, including views not used by the policy, repeatedly with execution
and transition events. With control logging disabled, the forwarding branch
also skipped observation-reference deduplication and had no durable journal.
The network queue filled while robot control continued independently. Old or
dropped feedback then left HIL-SERL with very few accepted transitions.

HIL-SERL's actual recovery cache contained one successful episode and only one
HUMAN transition, at control step 4. That row had `reward=0`, `done=false`, and
`mask=1`: Space was received on a heartbeat, and the old recorder counted the
episode as successful without recording its terminal outcome on the last real
sample. The original sparse cache is backed up and has not been rewritten.

## Repair

- PC2 prepares feedback with the same selected, resized/padded RGB views as
  inference. It retains float64 EEF poses, gripper state, wrench, TCP velocity,
  execution scales, target/reference fields, command IDs, and action labels.
  A bounded sender-owned cache avoids repeated image conversion. Raw local
  observations are not mutated.
- RTC feedback keeps a durable journal whenever an uploader is configured,
  independently of the machine-local diagnostic-log switch. Existing SVO
  reference storage and observation deduplication are retained.
- When Space ends an episode between execution events, the recorder marks the
  last real transition terminal with the success reward. It preserves that
  transition's action and before/after images and marks
  `terminal_signal_on_heartbeat=true`; it does not invent a heartbeat sample.
- Existing freshness, epoch, action-box, and command-label checks remain in
  place. No camera-age threshold, action limit, robot submission method, or
  native controller was relaxed or changed.

The PC2 source changes are limited to `droid/evaluation/openpi_rollout.py` and
`droid/evaluation/rtc_events.py`, plus transport/durability tests. Corresponding
changes were applied to the local DROID checkout without replacing its other
uncommitted work. HIL-SERL changes are in `examples/record_demos.py` and its tests.

## Validation

- Combined local regression: **67 tests and 18 subtests passed**.
- Isolated tests against PC2's deployed version: **14 tests passed**.
- Payload comparison with six synthetic 640×360 BGRA camera views and two
  observations: **11,061,347 bytes → 296,669 bytes**, a **37.29× reduction**.
  Selected image pixels exactly match inference; float64 poses and command
  values are unchanged.
- Real-network test from PC2 to an isolated HIL-SERL server on port 18001:
  **40 HUMAN transitions sent at 10 Hz, 40 unique transitions received**,
  zero upload errors, zero skipped events, and journaling active despite
  `DROID_CONTROL_LOGS=0`. It used simulated observations and made no robot/NUC
  connection. The server checked the reconstructed intervention actions.
- Regression tests cover Space arriving on an invalid heartbeat and verify
  one real saved transition with success reward, terminal flag, and zero
  bootstrap mask.

The repair is deployed to both machines. PC2's idle Web Console is reloaded
using its existing arguments and environment. The interactive HIL-SERL recorder
must be restarted by its operator to load the updated recorder code. No robot
rollout was started automatically.

## Next live verification

Start a fresh recording without `--load_cache`, reconnect PC2, and make a short
HIL demonstration. The `valid samples` count should grow during movement;
Space should increment the successful-episode bar. Inspect the final PC2
manifest for `upload_errors=0`, `remote_skipped_for_retry=0`, and a nonempty
journal path. A physical live run after this repair has not yet been verified.

Backups:

```text
PC2: /home/fnlp/dev/droid-infra-deploy-backups/20261016-feedback-transport/
HIL-SERL: /home/dckong/hil-serl-deploy-backups/20261016-feedback-transport/
```

Test outputs are in `artifacts/communication_check/feedback_repair_regression.log`,
`pc2_feedback_repair_tests.log`, and `cross_host_feedback_{server,client}.log`.

## Follow-up: reference failure after success/reset

The subsequent physical run exposed two defects not covered by the first,
transition-only cross-host test:

- Sensor-only `hil_intent` events were incorrectly passed to camera conversion.
  The manifest's first upload error was `camera 'exterior_image_0/37322041'
  image is missing`. Such events do not require images.
- The journal used its disk deduplication references in live uploads too. When
  an observation definition was skipped, later commands could reference a frame
  the server had never received. The reported missing ID
  `056ab84e1d304ab59ea69ac9ca6e97fe` was defined at journal line 688, then referenced
  at lines 690, 692, and 698. That run reported 529 skipped events and 1,282 upload
  errors after collection failed.

The correction separates the full live event from the deduplicated disk event.
Camera conversion applies only to image-bearing observation/execution/transition
events. The network sender uses references only for observation IDs explicitly
confirmed in a server ACK, with a bounded 256-ID cache. If the receiver has lost
a frame, it returns `observation_required`; the sender retries the same event ID
with its original exact frame. A cache miss does not latch a fatal collection
error. Mismatched IDs and malformed action data still fail explicitly.

Additional validation:

- 45 local tests and 15 subtests passed, including exact-frame retransmission,
  receiver eviction, deduplicated retries, and malformed-ID rejection.
- An expanded cross-host synthetic run sent 600 camera observations at 40 Hz,
  execution and transition events at 10 Hz, and sensor-only HIL intents. It
  included one collector reset, exceeded the receiver's 512-observation cache,
  and deliberately dropped one standalone observation definition. **All 150
  transitions arrived exactly once, with zero upload errors and zero queue
  drops.** No robot/NUC connection was used.

The corrected files are deployed to PC2 and HIL-SERL. The 51-transition successful
demo cached at 18:16:41 remains intact, with terminal reward 1, `done=true`, and
mask 0. It is backed up under
`/home/dckong/hil-serl-deploy-backups/20261016-reference-recovery/`. Resume it using
`--load_cache` after restarting the recorder and starting a fresh PC2 rollout.
The follow-up network logs are `reset_network_client.log` and
`reset_network_server.log` under `artifacts/communication_check/`.

## Follow-up: feedback saturation after the first demos

The next live run (PC2 rollout `eval__Fri_Oct_16_18:33:32_2026`) saved one good
demo, one 2-transition fragment, and then nothing: every incoming transition was
excluded as `reset_or_before_episode_start` and `queued_samples` stopped at 59.

Cause, from the PC2 journal and final manifest:

- PC2 produced about 86 feedback events/s: 29 observation, 10 execution,
  10 transition, and about 38 inference/diagnostic events. The serial
  one-ACK-per-event uploader shares the web console's GIL with the 425%-CPU rollout
  and delivered only about 27 events/s. Its 256-event queue stayed full:
  **41,784 events skipped**, and the rest arrived 10+ s late.
- HIL-SERL sets the episode start from real-time inference observations.
  Feedback that late was older than the Space/reset cutoff, so all of it was
  excluded. Episodes shorter than the lag got zero samples.
- One ACK eventually exceeded the 5 s timeout. The client kept the socket,
  so every later recv paired an event with the wrong ACK, until a keepalive
  timeout closed it: **64,188 upload errors**. Feedback never reconnected
  during that rollout.
- PC2's wired NIC `enp5s0` negotiates only 100 Mbps.

Repair:

- HIL-SERL advertises `rtc_feedback_event_types` (transition,
  transition_incomplete, transition_boundary, recovery_boundary, robot_reset, mode).
  PC2 uploads only those. Everything stays in the durable journal; the manifest
  reports `upload_event_types` and `remote_unsubscribed`. Without the metadata
  key, PC2 keeps the old upload-everything behaviour.
- PC2 converts the three feedback camera frames concurrently on its own
  executor, using the same `_to_rgb` as inference (pixels unchanged).
- Any failed upload drops the feedback socket; the next event reconnects and
  resends frames in full.
- HIL-SERL splits the exclusion into `episode_paused_or_resetting` and
  `sent_before_episode_start`, reports `feedback_backlog_s`, and prints a
  warning when feedback falls more than 1 s behind.

Validation:

- HIL-SERL: 70 tests passed locally; 28 RTC/recorder tests passed on the server.
- DROID on PC2, `droid` env, `DROID_CONTROL_LOGS=1`: 158 passed, versus 155
  for the unpatched baseline (3 new tests).
- Production-rate network test from PC2 to an isolated receiver on port 18001:
  40 Hz camera observations with SVO references, the live event mix, one
  mid-run reset, and one GIL-bound busy thread in the sender process. That
  contention is about 2x harsher than the live run, judged by upload-all
  throughput.

| Upload | Transitions delivered | Median / max backlog | Skipped |
| --- | ---: | ---: | ---: |
| All events (old) | 34 / 300 | 12.4 s / 20.5 s | 2,905 |
| Subscribed, serial conversion | 216 / 300 | 4.7 s / 9.8 s | 83 |
| Subscribed, parallel conversion (deployed) | 300 / 300 | 0.04 s / 0.14 s | 0 |

Backups:

```text
PC2: /home/fnlp/dev/droid-infra-deploy-backups/20261016-feedback-subscription/
HIL-SERL: /home/dckong/hil-serl-deploy-backups/20261016-feedback-subscription/
```

The HIL-SERL backup also holds the untouched resume cache. It contains
demo 1 (53 transitions, control steps 3–66) and the 2-transition fragment
(steps 249–250). A physical rollout with the deployed code has not yet been run.

## Live verification and late-epoch transitions

Rollout `eval__Fri_Oct_16_19:26:58_2026` with the deployed fix saved 4 demos.
The final manifest reported `upload_errors=2` (both at the final disconnect),
`remote_skipped_for_retry=1`, and `remote_unsubscribed=8893`. The feedback socket
carried 1.5 MB/s at 10 ACKs/s. Reconciling each saved demo against the journal:
364 of 365 eligible transitions were saved. All other gaps were PC2-side
HOLD, invalid pre-observation, or `transition_incomplete` steps.

The one miss (step 658) was adapter ordering, not transport. PC2 emits a
command's transition when the next command completes it, so at a HUMAN→RESUMING
switch the new epoch's `mode` event can arrive first. The adapter then dropped
the late transition as an old epoch. It also drained queued transitions on every
epoch change.

Now, a late `transition` from an earlier epoch of the same DROID episode is
accepted without moving the adapter's epoch backwards. The usual actor checks
still apply: excluded while paused or resetting, excluded if sent before the
episode start, and full transition validation. Late non-transition events and
retired DROID episodes stay excluded. Queued transitions are dropped only on a
new DROID session. Diagnostics report `late_epoch_transitions`.

Replaying that rollout's 1,121 subscribed events in journal order (synthetic
pixels, exact poses and labels, actor active throughout): the previous adapter
accepted 877/881 eligible transitions, dropping steps 395, 505, 658 and 1009 at
mode switches. The new adapter accepted 881/881, with no ingress errors.
HIL-SERL tests: 71 passed locally, 29 on the server. Backup:
`/home/dckong/hil-serl-deploy-backups/20261016-late-epoch-transition/`.
