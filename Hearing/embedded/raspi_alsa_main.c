/**
 * @file raspi_alsa_main.c
 * @brief Real-time Raspberry Pi / Linux ALSA full-duplex hearing-aid host runner.
 *
 * Streams mono 16-bit PCM audio from an ALSA capture device (e.g. USB headset mic
 * or I2S MEMS mic HAT) through `ha_process_frame()` in ultra-low-latency 2 ms
 * (32-sample @ 16 kHz) frames to an ALSA playback device.
 *
 * Build on Raspberry Pi OS:
 *   sudo apt install libasound2-dev
 *   make raspi
 * Run:
 *   ./hearing_aid_raspi plughw:1,0 plughw:1,0 16000
 */

#include "hearing_aid_core.h"

#include <alsa/asoundlib.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static volatile int g_running = 1;

static void handle_sigint(int sig) {
    (void)sig;
    g_running = 0;
}

static int open_pcm(snd_pcm_t **handle, const char *dev, snd_pcm_stream_t dir,
                    unsigned int rate, snd_pcm_uframes_t period) {
    int err = snd_pcm_open(handle, dev, dir, 0);
    if (err < 0) {
        fprintf(stderr, "ALSA open failed (%s): %s\n", dev, snd_strerror(err));
        return err;
    }

    snd_pcm_hw_params_t *hw;
    snd_pcm_hw_params_alloca(&hw);
    snd_pcm_hw_params_any(*handle, hw);
    snd_pcm_hw_params_set_access(*handle, hw, SND_PCM_ACCESS_RW_INTERLEAVED);
    snd_pcm_hw_params_set_format(*handle, hw, SND_PCM_FORMAT_S16_LE);
    snd_pcm_hw_params_set_channels(*handle, hw, 1);
    snd_pcm_hw_params_set_rate_near(*handle, hw, &rate, NULL);
    snd_pcm_hw_params_set_period_size_near(*handle, hw, &period, NULL);

    snd_pcm_uframes_t buf_size = period * 4;
    snd_pcm_hw_params_set_buffer_size_near(*handle, hw, &buf_size);

    err = snd_pcm_hw_params(*handle, hw);
    if (err < 0) {
        fprintf(stderr, "ALSA hw_params failed (%s): %s\n", dev, snd_strerror(err));
        snd_pcm_close(*handle);
        return err;
    }
    return snd_pcm_prepare(*handle);
}

int main(int argc, char **argv) {
    const char *cap_dev  = (argc > 1) ? argv[1] : "default";
    const char *play_dev = (argc > 2) ? argv[2] : "default";
    unsigned int fs      = (argc > 3) ? (unsigned int)atoi(argv[3]) : 16000U;
    const int frame_len  = 32; /* 2.0 ms @ 16 kHz */

    signal(SIGINT, handle_sigint);

    snd_pcm_t *cap_pcm = NULL, *play_pcm = NULL;
    if (open_pcm(&cap_pcm, cap_dev, SND_PCM_STREAM_CAPTURE, fs, (snd_pcm_uframes_t)frame_len) < 0) {
        return 1;
    }
    if (open_pcm(&play_pcm, play_dev, SND_PCM_STREAM_PLAYBACK, fs, (snd_pcm_uframes_t)frame_len) < 0) {
        snd_pcm_close(cap_pcm);
        return 1;
    }

    HearingAidState ha;
    if (ha_init(&ha, (int)fs) != 0) {
        fprintf(stderr, "Unsupported sample rate %u Hz.\n", fs);
        snd_pcm_close(cap_pcm);
        snd_pcm_close(play_pcm);
        return 1;
    }
    HaSceneClass last_scene = ha.current_scene;

    int16_t pcm_in[HA_MAX_FRAME_SIZE];
    int16_t pcm_out[HA_MAX_FRAME_SIZE];
    float   f_in[HA_MAX_FRAME_SIZE];
    float   f_out[HA_MAX_FRAME_SIZE];

    printf("Raspberry Pi ALSA Hearing Aid running (%s -> %s, fs=%u Hz, frame=%d)... Ctrl+C to stop.\n",
           cap_dev, play_dev, fs, frame_len);

    while (g_running) {
        snd_pcm_sframes_t r = snd_pcm_readi(cap_pcm, pcm_in, (snd_pcm_uframes_t)frame_len);
        if (r < 0) {
            snd_pcm_recover(cap_pcm, (int)r, 1);
            continue;
        }
        int n = (int)r;
        for (int i = 0; i < n; ++i) {
            f_in[i] = (float)pcm_in[i] / 32768.0f;
        }

        ha_process_frame(&ha, f_in, f_out, n);
        if (ha.current_scene != last_scene) {
            last_scene = ha.current_scene;
            printf("[Scene] Switched to: %s\n", ha_scene_name(last_scene));
        }

        for (int i = 0; i < n; ++i) {
            float s = (f_out[i] > 1.0f) ? 1.0f : ((f_out[i] < -1.0f) ? -1.0f : f_out[i]);
            pcm_out[i] = (int16_t)(s * 32767.0f);
        }

        snd_pcm_sframes_t w = snd_pcm_writei(play_pcm, pcm_out, (snd_pcm_uframes_t)n);
        if (w < 0) {
            snd_pcm_recover(play_pcm, (int)w, 1);
        }
    }

    snd_pcm_drain(play_pcm);
    snd_pcm_close(cap_pcm);
    snd_pcm_close(play_pcm);
    printf("\nStopped cleanly.\n");
    return 0;
}
