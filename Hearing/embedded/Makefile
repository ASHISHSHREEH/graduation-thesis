CC      ?= gcc
CFLAGS  ?= -std=c99 -O3 -Wall -Wextra -Wpedantic
LDFLAGS ?= -lm

all: wav_test

wav_test: hearing_aid_core.c wav_harness_main.c
	$(CC) $(CFLAGS) -o hearing_aid_wav_test hearing_aid_core.c wav_harness_main.c $(LDFLAGS)

raspi: hearing_aid_core.c raspi_alsa_main.c
	$(CC) $(CFLAGS) -march=native -o hearing_aid_raspi hearing_aid_core.c raspi_alsa_main.c $(LDFLAGS) -lasound

clean:
	rm -f hearing_aid_wav_test hearing_aid_raspi
