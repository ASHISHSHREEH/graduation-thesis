/**
 * @file wav_harness_main.c
 * @brief Portable C99 offline WAV test harness for `hearing_aid_core` (zero external deps).
 */

#include "hearing_aid_core.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma pack(push, 1)
typedef struct {
    char     riff[4];
    uint32_t file_size;
    char     wave[4];
    char     fmt[4];
    uint32_t fmt_size;
    uint16_t audio_fmt;
    uint16_t channels;
    uint32_t sample_rate;
    uint32_t byte_rate;
    uint16_t block_align;
    uint16_t bits_per_sample;
    char     data[4];
    uint32_t data_size;
} WavHeader;
#pragma pack(pop)

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input_16bit_mono.wav> <output.wav>\n", argv[0]);
        return 1;
    }

    FILE *fin = fopen(argv[1], "rb");
    if (!fin) { perror("open input"); return 1; }

    WavHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, fin) != 1 || memcmp(hdr.riff, "RIFF", 4) != 0) {
        fprintf(stderr, "Unsupported WAV header (expected canonical 44-byte PCM WAV).\n");
        fclose(fin);
        return 1;
    }

    FILE *fout = fopen(argv[2], "wb");
    if (!fout) { perror("open output"); fclose(fin); return 1; }
    fwrite(&hdr, sizeof(hdr), 1, fout);

    HearingAidState ha;
    if (ha_init(&ha, (int)hdr.sample_rate) != 0) {
        fprintf(stderr, "Unsupported sample rate %u Hz.\n", hdr.sample_rate);
        fclose(fin);
        fclose(fout);
        return 1;
    }

    const int frame_len = 32;
    int16_t in_pcm[HA_MAX_FRAME_SIZE];
    int16_t out_pcm[HA_MAX_FRAME_SIZE];
    float   in_f[HA_MAX_FRAME_SIZE];
    float   out_f[HA_MAX_FRAME_SIZE];
    size_t  total = 0;

    while (1) {
        size_t got = fread(in_pcm, sizeof(int16_t), (size_t)frame_len, fin);
        if (got == 0) break;
        for (size_t i = 0; i < got; ++i) in_f[i] = (float)in_pcm[i] / 32768.0f;
        ha_process_frame(&ha, in_f, out_f, (int)got);
        for (size_t i = 0; i < got; ++i) {
            float s = (out_f[i] > 1.0f) ? 1.0f : ((out_f[i] < -1.0f) ? -1.0f : out_f[i]);
            out_pcm[i] = (int16_t)(s * 32767.0f);
        }
        fwrite(out_pcm, sizeof(int16_t), got, fout);
        total += got;
    }

    fclose(fin);
    fclose(fout);
    printf("Processed %zu samples at %u Hz -> %s (final scene: %s)\n",
           total, hdr.sample_rate, argv[2], ha_scene_name(ha.current_scene));
    return 0;
}
