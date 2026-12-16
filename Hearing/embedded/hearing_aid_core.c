/**
 * @file hearing_aid_core.c
 * @brief Zero-allocation C99 implementation of the Step 2 + Step 3 Hearing Aid DSP kernel.
 */

#include "hearing_aid_core.h"

#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* IIR all-pass phase-splitter pairs (see python/hearing_aid_dsp.py `_SHIFTER_COEFFS`). */
typedef struct {
    int   sample_rate;
    int   sections;
    float a[HA_SHIFT_MAX_SECTIONS];
    float b[HA_SHIFT_MAX_SECTIONS];
} HaShifterDesign;

static const HaShifterDesign k_shifter_designs[] = {
    { 16000, 5,
      { -0.058021447309959596f, -0.3967900809958727f, -0.7176760053543209f, -0.889976832858878f, -0.9668754874717645f, 0.0f },
      { -0.20814312234672325f, -0.5750865164441177f, -0.8204003967079666f, -0.9359260897493805f, -0.9897607022793657f, 0.0f } },
    { 22050, 5,
      { -0.06561664135346718f, -0.4323115400235672f, -0.7519915519151845f, -0.9094499608135816f, -0.9740752449573538f, 0.0f },
      { -0.23160122703505362f, -0.6135640460853443f, -0.8474444386744493f, -0.9487283630262379f, -0.9920918360325877f, 0.0f } },
    { 32000, 6,
      { -0.05278331235951704f, -0.3680488441171423f, -0.6835611558896696f, -0.8649509088616526f, -0.9478703808062151f, -0.9841246784994803f },
      { -0.19083949886827847f, -0.5406137446074178f, -0.7903342983203551f, -0.9149999650021475f, -0.9694595343530453f, -0.9950867108397687f } },
    { 44100, 6,
      { -0.05924788418535375f, -0.39618277500393156f, -0.7055643693197408f, -0.878026495115458f, -0.9554956100278439f, -0.9871778519797081f },
      { -0.21043931448636036f, -0.5681761059921491f, -0.807077806040308f, -0.9252114806418632f, -0.9746972727055122f, -0.9960930724610976f } },
    { 48000, 6,
      { -0.05271451221643693f, -0.35830822883922514f, -0.6734316293660207f, -0.8684679109454781f, -0.9542861558568841f, -0.9873980227290834f },
      { -0.1879880141816434f, -0.5266899439518669f, -0.78786480847073f, -0.9212327424536491f, -0.9746297963460793f, -0.9962049014872877f } },
};

static inline float clampf_val(float x, float lo, float hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static inline float db_to_lin(float db) {
    return powf(10.0f, db * 0.05f);
}

static inline float lin_to_db(float lin) {
    return 20.0f * log10f((lin > 1e-7f) ? lin : 1e-7f);
}

static void biquad_reset(HaBiquad *bq) {
    bq->z1 = 0.0f;
    bq->z2 = 0.0f;
}

static inline float biquad_step(HaBiquad *bq, float x) {
    float y = bq->b0 * x + bq->z1;
    bq->z1 = bq->b1 * x - bq->a1 * y + bq->z2;
    bq->z2 = bq->b2 * x - bq->a2 * y;
    return y;
}

static void design_butterworth2(HaBiquad *bq, float fc_hz, float fs, int highpass) {
    float w0 = 2.0f * (float)M_PI * clampf_val(fc_hz / fs, 1e-4f, 0.45f);
    float k = tanf(0.5f * w0);
    float k2 = k * k;
    float root2 = 1.41421356237f;
    float norm = 1.0f / (1.0f + root2 * k + k2);

    if (highpass) {
        bq->b0 = norm;
        bq->b1 = -2.0f * norm;
        bq->b2 = norm;
    } else {
        bq->b0 = k2 * norm;
        bq->b1 = 2.0f * bq->b0;
        bq->b2 = bq->b0;
    }
    bq->a1 = 2.0f * (k2 - 1.0f) * norm;
    bq->a2 = (1.0f - root2 * k + k2) * norm;
    biquad_reset(bq);
}

static void design_lr4_pair(HaLR4Section *lp, HaLR4Section *hp, HaBiquad *ap, float fc_hz, float fs) {
    HaBiquad b_lp, b_hp;
    design_butterworth2(&b_lp, fc_hz, fs, 0);
    design_butterworth2(&b_hp, fc_hz, fs, 1);

    lp->s[0] = b_lp;
    lp->s[1] = b_lp;
    hp->s[0] = b_hp;
    hp->s[1] = b_hp;

    if (ap != NULL) {
        /* 2nd-order all-pass matching LR4 phase sum: (a2 + a1*z^-1 + z^-2) / (1 + a1*z^-1 + a2*z^-2) */
        ap->b0 = b_lp.a2;
        ap->b1 = b_lp.a1;
        ap->b2 = 1.0f;
        ap->a1 = b_lp.a1;
        ap->a2 = b_lp.a2;
        biquad_reset(ap);
    }
}

static void design_peaking_eq(HaBiquad *bq, float fs, float f0_hz, float gain_db, float q) {
    if (fabsf(gain_db) < 1e-3f || f0_hz >= 0.48f * fs) {
        bq->b0 = 1.0f; bq->b1 = 0.0f; bq->b2 = 0.0f;
        bq->a1 = 0.0f; bq->a2 = 0.0f;
        return;
    }
    float a_amp = powf(10.0f, gain_db / 40.0f);
    float w0 = 2.0f * (float)M_PI * f0_hz / fs;
    float alpha = sinf(w0) / (2.0f * q);
    float cos_w0 = cosf(w0);

    float b0 = 1.0f + alpha * a_amp;
    float b1 = -2.0f * cos_w0;
    float b2 = 1.0f - alpha * a_amp;
    float a0 = 1.0f + alpha / a_amp;
    float a1 = -2.0f * cos_w0;
    float a2 = 1.0f - alpha / a_amp;

    bq->b0 = b0 / a0;
    bq->b1 = b1 / a0;
    bq->b2 = b2 / a0;
    bq->a1 = a1 / a0;
    bq->a2 = a2 / a0;
}

static float wdrc_step(HaWDRCBand *b, float x) {
    float mag = fabsf(x);
    float alpha = (mag > b->env) ? b->alpha_attack : b->alpha_release;
    b->env = alpha * b->env + (1.0f - alpha) * mag;

    float level_db = lin_to_db(b->env);
    float r = (b->ratio > 1.0f) ? b->ratio : 1.0f;
    float w = (b->knee_db > 0.0f) ? b->knee_db : 0.0f;
    float out_db = level_db;

    if (w > 0.0f && 2.0f * fabsf(level_db - b->threshold_dbfs) <= w) {
        float over = level_db - b->threshold_dbfs + 0.5f * w;
        out_db = level_db + ((1.0f / r - 1.0f) * (over * over)) / (2.0f * w);
    } else if (level_db > b->threshold_dbfs) {
        out_db = b->threshold_dbfs + (level_db - b->threshold_dbfs) / r;
    }

    float gain_db = (out_db - level_db) + b->makeup_gain_db;
    return x * db_to_lin(gain_db);
}

int ha_init(HearingAidState *st, int sample_rate) {
    memset(st, 0, sizeof(*st));
    const HaShifterDesign *design = NULL;
    for (size_t i = 0; i < sizeof(k_shifter_designs) / sizeof(k_shifter_designs[0]); ++i) {
        if (k_shifter_designs[i].sample_rate == sample_rate) design = &k_shifter_designs[i];
    }
    long taps = lroundf(0.009f * (float)sample_rate);
    if (design == NULL || taps < 1 || taps > HA_AFC_TAPS_MAX) {
        return -1;
    }
    st->sample_rate = sample_rate;
    st->enabled = 1;

    /* 1. AFC configuration (VSS-NLMS; decorrelation comes from the frequency shifter) */
    st->afc_enabled = 1;
    st->afc_taps = (int)taps;
    st->afc_step_size = 0.002f;
    st->afc_vss_weight = 0.10f;
    st->afc_leakage = 1e-5f;
    st->afc_e_pwr = 1e-4f;

    /* 1b. Forward-path frequency shifter */
    st->shift_enabled = 1;
    st->shift_sections = design->sections;
    for (int i = 0; i < design->sections; ++i) {
        st->shift_ca[i] = design->a[i];
        st->shift_cb[i] = design->b[i];
    }
    ha_set_frequency_shift(st, 10.0f);

    /* 2. 4-Band LR4 Crossover at 500, 1500, 3500 Hz */
    float fs = (float)st->sample_rate;
    design_lr4_pair(&st->lp1, &st->hp1, &st->ap1, 500.0f, fs);
    design_lr4_pair(&st->lp2, &st->hp2, NULL,     1500.0f, fs);
    design_lr4_pair(&st->lp3, &st->hp3, &st->ap3, 3500.0f, fs);

    /* 3. Per-band WDRC defaults */
    const float thresh[4]  = { -35.0f, -38.0f, -42.0f, -45.0f };
    const float ratios[4]  = {   1.5f,   1.8f,   2.2f,   2.5f };
    const float makeup[4]  = {   4.0f,   7.0f,  10.0f,  12.0f };
    const float atk_ms[4]  = {   8.0f,   6.0f,   4.0f,   3.0f };
    const float rel_ms[4]  = { 100.0f,  80.0f,  60.0f,  50.0f };
    for (int b = 0; b < HA_NUM_BANDS; ++b) {
        HaWDRCBand *band = &st->wdrc[b];
        band->threshold_dbfs = thresh[b];
        band->ratio = ratios[b];
        band->base_ratio = ratios[b];
        band->knee_db = 6.0f;
        band->makeup_gain_db = makeup[b];
        band->base_makeup_db = makeup[b];
        band->base_release_ms = rel_ms[b];
        band->alpha_attack = expf(-1.0f / fmaxf(1.0f, (atk_ms[b] / 1000.0f) * fs));
        band->alpha_release = expf(-1.0f / fmaxf(1.0f, (rel_ms[b] / 1000.0f) * fs));
        band->env = 1e-6f;
    }

    /* 4. Audiogram EQ defaults */
    const float eq_freqs[4] = { 500.0f, 1000.0f, 2000.0f, 4000.0f };
    const float eq_gains[4] = {   0.0f,    2.0f,    5.0f,    7.0f };
    const float eq_qs[4]    = {   0.9f,    1.0f,    1.0f,    1.0f };
    for (int i = 0; i < HA_EQ_BANDS; ++i) {
        design_peaking_eq(&st->eq[i], fs, eq_freqs[i], eq_gains[i], eq_qs[i]);
        biquad_reset(&st->eq[i]);
    }

    /* 5. Output Safety Limiter (AGCo) */
    st->lim_ceiling_dbfs = -3.0f;
    st->lim_ratio = 12.0f;
    st->lim_alpha_a = expf(-1.0f / fmaxf(1.0f, 0.001f * fs));
    st->lim_alpha_r = expf(-1.0f / fmaxf(1.0f, 0.040f * fs));
    st->lim_env = 1e-6f;

    /* 6. Scene classifier defaults */
    st->scene_adaptive_enabled = 1;
    st->current_scene = HA_SCENE_SPEECH_QUIET;
    st->candidate_scene = HA_SCENE_SPEECH_QUIET;
    st->noise_floor_pwr = 1e-6f;
    for (int i = 0; i < 4; ++i) st->scene_scores[i] = 0.25f;
    return 0;
}

void ha_set_frequency_shift(HearingAidState *st, float shift_hz) {
    st->shift_dphi = 2.0 * M_PI * (double)shift_hz / (double)st->sample_rate;
}

static float shifter_cascade(float x, const float *c, float (*s)[4], int n) {
    for (int i = 0; i < n; ++i) {
        float y = c[i] * (x - s[i][3]) + s[i][1];
        s[i][1] = s[i][0];
        s[i][0] = x;
        s[i][3] = s[i][2];
        s[i][2] = y;
        x = y;
    }
    return x;
}

static float shifter_step(HearingAidState *st, float u) {
    if (!st->shift_enabled) return u;
    float re = shifter_cascade(u, st->shift_ca, st->shift_sa, st->shift_sections);
    float im_now = shifter_cascade(u, st->shift_cb, st->shift_sb, st->shift_sections);
    float im = st->shift_q_delay;            /* extra z^-1 on the Q branch */
    st->shift_q_delay = im_now;
    float out = re * (float)cos(st->shift_phi) - im * (float)sin(st->shift_phi);
    st->shift_phi += st->shift_dphi;
    if (st->shift_phi >= 2.0 * M_PI) st->shift_phi -= 2.0 * M_PI;
    return out;
}

void ha_apply_scene_profile(HearingAidState *st, HaSceneClass scene) {
    float rel_scale = 1.0f, ratio_scale = 1.0f, makeup_off = 0.0f, hf_boost = 0.0f;
    switch (scene) {
        case HA_SCENE_SPEECH_QUIET:
            rel_scale = 1.0f; ratio_scale = 1.0f; makeup_off = 0.0f; hf_boost = 0.0f;
            break;
        case HA_SCENE_SPEECH_NOISE:
            rel_scale = 0.85f; ratio_scale = 1.05f; makeup_off = 0.5f; hf_boost = 2.0f;
            break;
        case HA_SCENE_NOISE:
            rel_scale = 1.5f; ratio_scale = 0.90f; makeup_off = -3.0f; hf_boost = -1.0f;
            break;
        case HA_SCENE_MUSIC:
            rel_scale = 5.0f; ratio_scale = 0.65f; makeup_off = -1.0f; hf_boost = 0.0f;
            break;
    }

    float fs = (float)st->sample_rate;
    for (int b = 0; b < HA_NUM_BANDS; ++b) {
        HaWDRCBand *band = &st->wdrc[b];
        float new_rel_ms = fmaxf(15.0f, band->base_release_ms * rel_scale);
        band->alpha_release = expf(-1.0f / fmaxf(1.0f, (new_rel_ms / 1000.0f) * fs));
        band->ratio = fmaxf(1.0f, 1.0f + (band->base_ratio - 1.0f) * ratio_scale);
        band->makeup_gain_db = band->base_makeup_db + makeup_off;
    }

    design_peaking_eq(&st->eq[2], fs, 2000.0f, 5.0f + hf_boost, 1.0f);
    design_peaking_eq(&st->eq[3], fs, 4000.0f, 7.0f + hf_boost, 1.0f);
}

const char *ha_scene_name(HaSceneClass scene) {
    switch (scene) {
        case HA_SCENE_SPEECH_QUIET: return "speech_in_quiet";
        case HA_SCENE_SPEECH_NOISE: return "speech_in_noise";
        case HA_SCENE_NOISE:        return "noise";
        case HA_SCENE_MUSIC:        return "music";
        default:                    return "unknown";
    }
}

static void update_scene_classifier(HearingAidState *st, const float *buf, int n) {
    if (!st->scene_adaptive_enabled || n <= 0) return;
    st->frame_counter++;

    float sum_sq = 0.0f;
    int zc = 0;
    for (int i = 0; i < n; ++i) {
        float v = buf[i];
        sum_sq += v * v;
        if ((v >= 0.0f && st->prev_sample < 0.0f) || (v < 0.0f && st->prev_sample >= 0.0f)) {
            zc++;
        }
        st->prev_sample = v;
    }
    float pwr = sum_sq / (float)n;
    float rms = sqrtf(pwr + 1e-12f);
    float zcr = (float)zc / (float)n;

    st->env_hist[st->env_ptr] = rms;
    st->env_ptr = (st->env_ptr + 1) % 32;
    if (st->env_count < 32) st->env_count++;

    float env_mean = 0.0f;
    for (int i = 0; i < st->env_count; ++i) env_mean += st->env_hist[i];
    env_mean /= (float)st->env_count;

    float env_var = 0.0f;
    for (int i = 0; i < st->env_count; ++i) {
        float d = st->env_hist[i] - env_mean;
        env_var += d * d;
    }
    float mod_depth = sqrtf(env_var / (float)st->env_count) / (env_mean + 1e-12f);

    if (st->frame_counter <= 8) {
        st->noise_floor_pwr = 0.5f * st->noise_floor_pwr + 0.5f * fmaxf(pwr, 1e-8f);
    } else if (pwr < st->noise_floor_pwr) {
        st->noise_floor_pwr = 0.90f * st->noise_floor_pwr + 0.10f * pwr;
    } else {
        float alpha_rise = (mod_depth > 0.25f) ? 0.998f : 0.985f;
        st->noise_floor_pwr = alpha_rise * st->noise_floor_pwr + (1.0f - alpha_rise) * pwr;
    }
    float snr_db = 10.0f * log10f((pwr + 1e-12f) / (st->noise_floor_pwr + 1e-12f));

    /* Score the 4 scene hypotheses */
    float s_noise = 1.6f * clampf_val((0.25f - mod_depth) / 0.20f, 0.0f, 1.0f)
                  + 1.2f * clampf_val((zcr - 0.14f) / 0.18f, 0.0f, 1.0f)
                  + 0.8f * clampf_val((6.0f - snr_db) / 8.0f, 0.0f, 1.0f);

    float s_music = 1.5f * clampf_val((0.32f - mod_depth) / 0.25f, 0.0f, 1.0f)
                  + 1.4f * clampf_val((0.12f - zcr) / 0.10f, 0.0f, 1.0f)
                  + 0.6f * clampf_val((snr_db - 6.0f) / 10.0f, 0.0f, 1.0f);

    float speech_mod = clampf_val((mod_depth - 0.22f) / 0.35f, 0.0f, 1.0f);
    float s_sp_quiet = 1.8f * speech_mod + 0.8f * clampf_val((snr_db - 10.0f) / 10.0f, 0.0f, 1.0f);
    float s_sp_noise = 1.5f * speech_mod + 1.0f * clampf_val((12.0f - snr_db) / 10.0f, 0.0f, 1.0f);

    float raw[4] = {
        fmaxf(0.01f, s_sp_quiet),
        fmaxf(0.01f, s_sp_noise),
        fmaxf(0.01f, s_noise),
        fmaxf(0.01f, s_music)
    };
    float sum = raw[0] + raw[1] + raw[2] + raw[3];
    for (int i = 0; i < 4; ++i) {
        st->scene_scores[i] = 0.85f * st->scene_scores[i] + 0.15f * (raw[i] / sum);
    }

    int best = 0;
    for (int i = 1; i < 4; ++i) {
        if (st->scene_scores[i] > st->scene_scores[best]) best = i;
    }
    HaSceneClass cand = (HaSceneClass)best;
    if (cand == st->candidate_scene) {
        st->candidate_streak++;
    } else {
        st->candidate_scene = cand;
        st->candidate_streak = 1;
    }
    if (cand != st->current_scene && st->candidate_streak >= 10) {
        st->current_scene = cand;
        ha_apply_scene_profile(st, cand);
    }
}

void ha_process_frame(HearingAidState *st, const float *in_frame, float *out_frame, int num_samples) {
    if (!st->enabled) {
        memcpy(out_frame, in_frame, (size_t)num_samples * sizeof(float));
        return;
    }

    float err_buf[HA_MAX_FRAME_SIZE];
    int n_proc = (num_samples <= HA_MAX_FRAME_SIZE) ? num_samples : HA_MAX_FRAME_SIZE;

    for (int i = 0; i < n_proc; ++i) {
        /* 1. Adaptive Feedback Cancellation */
        float f_hat = 0.0f;
        if (st->afc_enabled) {
            for (int k = 0; k < st->afc_taps; ++k) {
                f_hat += st->afc_w[k] * st->afc_y_hist[k];
            }
        }
        float err = in_frame[i] - f_hat;
        err_buf[i] = err;

        /* 2. 4-Band LR4 Phase-Aligned Crossover */
        float low12 = biquad_step(&st->lp2.s[1], biquad_step(&st->lp2.s[0], err));
        float hi34  = biquad_step(&st->hp2.s[1], biquad_step(&st->hp2.s[0], err));
        low12 = biquad_step(&st->ap3, low12);
        hi34  = biquad_step(&st->ap1, hi34);

        float b1 = biquad_step(&st->lp1.s[1], biquad_step(&st->lp1.s[0], low12));
        float b2 = biquad_step(&st->hp1.s[1], biquad_step(&st->hp1.s[0], low12));
        float b3 = biquad_step(&st->lp3.s[1], biquad_step(&st->lp3.s[0], hi34));
        float b4 = biquad_step(&st->hp3.s[1], biquad_step(&st->hp3.s[0], hi34));

        /* 3. Per-Band WDRC */
        float u = wdrc_step(&st->wdrc[0], b1)
                + wdrc_step(&st->wdrc[1], b2)
                + wdrc_step(&st->wdrc[2], b3)
                + wdrc_step(&st->wdrc[3], b4);

        /* 4. Audiogram Parametric EQ */
        for (int q = 0; q < HA_EQ_BANDS; ++q) {
            u = biquad_step(&st->eq[q], u);
        }

        /* 5. Single-sideband frequency shift (decorrelates the AFC loop) */
        u = shifter_step(st, u);

        /* 6. Output Safety Limiter (AGCo) + soft ceiling */
        float mag = fabsf(u);
        float alpha = (mag > st->lim_env) ? st->lim_alpha_a : st->lim_alpha_r;
        st->lim_env = alpha * st->lim_env + (1.0f - alpha) * mag;
        float lvl_db = lin_to_db(st->lim_env);
        if (lvl_db > st->lim_ceiling_dbfs) {
            float out_db = st->lim_ceiling_dbfs + (lvl_db - st->lim_ceiling_dbfs) / st->lim_ratio;
            u *= db_to_lin(out_db - lvl_db);
        }
        float y_out = tanhf(u);
        out_frame[i] = y_out;

        /* 7. Update AFC weights (VSS-NLMS) & regressor history */
        if (st->afc_enabled) {
            const int taps = st->afc_taps;
            st->afc_e_pwr = 0.99f * st->afc_e_pwr + 0.01f * (err * err);
            float y_norm = 0.0f;
            for (int k = 0; k < taps; ++k) {
                y_norm += st->afc_y_hist[k] * st->afc_y_hist[k];
            }
            float denom = y_norm + (float)taps * st->afc_vss_weight * st->afc_e_pwr + 1e-4f;
            float mu_eff = st->afc_step_size / denom;

            float w_norm_sq = 0.0f;
            float leak = 1.0f - st->afc_leakage;
            for (int k = 0; k < taps; ++k) {
                st->afc_w[k] = leak * st->afc_w[k] + mu_eff * err * st->afc_y_hist[k];
                w_norm_sq += st->afc_w[k] * st->afc_w[k];
            }
            if (w_norm_sq > 2.25f) {
                float s = 1.5f / sqrtf(w_norm_sq);
                for (int k = 0; k < taps; ++k) st->afc_w[k] *= s;
                st->afc_clamp_events++;
            }

            for (int k = taps - 1; k > 0; --k) {
                st->afc_y_hist[k] = st->afc_y_hist[k - 1];
            }
            st->afc_y_hist[0] = y_out;
        }
    }

    update_scene_classifier(st, err_buf, n_proc);
}
