/**
 * @file hearing_aid_core.h
 * @brief Fixed-memory, real-time C99 hearing-aid DSP kernel for embedded ARM/Raspberry Pi.
 *
 * Implements closed-loop-ready hearing aid processing with zero heap allocation:
 *   1. Adaptive Feedback Cancellation (VSS-NLMS, taps = 9 ms at the sample rate)
 *   2. Frame-level Acoustic Scene Classification (speech_quiet / speech_noise / noise / music)
 *   3. 4-Band Phase-Compensated Linkwitz-Riley (LR4) Crossover
 *   4. Per-Band Soft-Knee Wide Dynamic Range Compression (WDRC)
 *   5. 4-Band Audiogram Parametric Equalizer
 *   6. Single-sideband frequency shifter (AFC decorrelation, IIR all-pass Hilbert pair)
 *   7. Fast-Attack AGCo Output Safety Limiter
 *
 * Mirrors the Python reference (`python/hearing_aid_dsp.py`) default configuration
 * except for spectral noise reduction, which is not implemented in C.
 */

#ifndef HEARING_AID_CORE_H
#define HEARING_AID_CORE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HA_MAX_FRAME_SIZE     128
#define HA_AFC_TAPS_MAX       432  /* 9 ms (3 ms acoustic delay + 6 ms path tail) at 48 kHz */
#define HA_NUM_BANDS          4
#define HA_EQ_BANDS           4
#define HA_SHIFT_MAX_SECTIONS 6

typedef enum {
    HA_SCENE_SPEECH_QUIET = 0,
    HA_SCENE_SPEECH_NOISE = 1,
    HA_SCENE_NOISE        = 2,
    HA_SCENE_MUSIC        = 3
} HaSceneClass;

typedef struct {
    float b0, b1, b2;
    float a1, a2;
    float z1, z2;
} HaBiquad;

typedef struct {
    HaBiquad s[2]; /* 4th-order LR4 = cascade of two 2nd-order Butterworth sections */
} HaLR4Section;

typedef struct {
    float threshold_dbfs;
    float ratio;
    float base_ratio;
    float knee_db;
    float makeup_gain_db;
    float base_makeup_db;
    float alpha_attack;
    float alpha_release;
    float base_release_ms;
    float env;
} HaWDRCBand;

typedef struct {
    int sample_rate;
    int enabled;

    /* 1. VSS-NLMS Adaptive Feedback Cancellation */
    int   afc_enabled;
    int   afc_taps;                    /* round(9 ms * fs) <= HA_AFC_TAPS_MAX */
    float afc_w[HA_AFC_TAPS_MAX];
    float afc_y_hist[HA_AFC_TAPS_MAX];
    float afc_step_size;
    float afc_vss_weight;
    float afc_leakage;
    float afc_e_pwr;
    unsigned long afc_clamp_events;    /* weight-norm safety clamp engagements (0 when converging) */

    /* 1b. Forward-path SSB frequency shifter (decorrelates the AFC loop) */
    int    shift_enabled;
    int    shift_sections;
    float  shift_ca[HA_SHIFT_MAX_SECTIONS];
    float  shift_cb[HA_SHIFT_MAX_SECTIONS];
    float  shift_sa[HA_SHIFT_MAX_SECTIONS][4];   /* x1, x2, y1, y2 */
    float  shift_sb[HA_SHIFT_MAX_SECTIONS][4];
    float  shift_q_delay;
    double shift_phi;
    double shift_dphi;

    /* 2. 4-band phase-compensated LR4 crossover */
    HaLR4Section lp1, hp1, lp2, hp2, lp3, hp3;
    HaBiquad     ap1, ap3;

    /* 3. Per-band WDRC */
    HaWDRCBand wdrc[HA_NUM_BANDS];

    /* 4. Audiogram EQ */
    HaBiquad eq[HA_EQ_BANDS];

    /* 5. Output safety limiter (AGCo) */
    float lim_ceiling_dbfs;
    float lim_ratio;
    float lim_alpha_a;
    float lim_alpha_r;
    float lim_env;

    /* 6. Lightweight frame-level Scene Classifier */
    int          scene_adaptive_enabled;
    HaSceneClass current_scene;
    HaSceneClass candidate_scene;
    int          candidate_streak;
    float        env_hist[32];
    int          env_ptr;
    int          env_count;
    float        noise_floor_pwr;
    float        scene_scores[4];
    float        prev_sample;
    int          frame_counter;
} HearingAidState;

/**
 * Initialize all filters, WDRC bands, EQ, limiter, AFC, frequency shifter and scene classifier.
 * Returns 0 on success, -1 if `sample_rate` is unsupported (no phase-splitter design, or the
 * AFC would need more than HA_AFC_TAPS_MAX taps). On failure the state is not usable.
 */
int ha_init(HearingAidState *st, int sample_rate);

/** Set the forward-path frequency shift in Hz (default 10 Hz). Set `shift_enabled = 0` to bypass. */
void ha_set_frequency_shift(HearingAidState *st, float shift_hz);

/** Process one audio frame of `num_samples` (`num_samples <= HA_MAX_FRAME_SIZE`). */
void ha_process_frame(HearingAidState *st, const float *in_frame, float *out_frame, int num_samples);

/** Apply a scene-specific DSP parameter profile (WDRC release/ratio + EQ tilt). */
void ha_apply_scene_profile(HearingAidState *st, HaSceneClass scene);

/** Return human-readable string for a scene class enum. */
const char *ha_scene_name(HaSceneClass scene);

#ifdef __cplusplus
}
#endif

#endif /* HEARING_AID_CORE_H */
