# chat-title C99 runtime. `make` builds libchat_title.a and the ctitle JSON CLI;
# `make test` runs the Python driver over model/fixtures.json.
CC ?= cc
CFLAGS ?= -std=c99 -Wall -Wextra -pedantic -O2
LDLIBS = -lm

SRC = chat_title.c sql.c utf8.c title_bin.c
OBJ = $(SRC:.c=.o)

all: libchat_title.a ctitle

libchat_title.a: $(OBJ)
	ar rcs $@ $(OBJ)

ctitle: ctitle.o $(OBJ)
	$(CC) $(CFLAGS) -o $@ ctitle.o $(OBJ) $(LDLIBS)

%.o: %.c
	$(CC) $(CFLAGS) -c -o $@ $<

# Regenerates title_bin.c/title_bin.h from ../model/title.bin.
title_bin.c: gen_bin.py ../model/title.bin
	python3 gen_bin.py

test: ctitle
	python3 test_chat_title.py

clean:
	rm -f $(OBJ) ctitle.o libchat_title.a ctitle

.PHONY: all test clean
