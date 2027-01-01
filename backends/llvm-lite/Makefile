CC ?= cc
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror -fPIC
LDFLAGS ?= -ldl -lpthread

OUT_DIR ?= build
LIB_OBJ := $(OUT_DIR)/beaver_llvm_lite.o
LIB_A := $(OUT_DIR)/libbeaver_llvm_lite.a
WORKER_BIN := $(OUT_DIR)/beaver-llvm-lite
TEST_BIN := $(OUT_DIR)/test_llvm_lite

.PHONY: all test clean

all: $(LIB_A) $(WORKER_BIN)

$(OUT_DIR):
	mkdir -p $(OUT_DIR)

$(LIB_OBJ): src/beaver_llvm_lite.c include/beaver_llvm_lite.h | $(OUT_DIR)
	$(CC) $(CFLAGS) -Iinclude -c $< -o $@

$(LIB_A): $(LIB_OBJ)
	ar rcs $@ $<

$(WORKER_BIN): src/worker_main.c $(LIB_A) include/beaver_llvm_lite.h | $(OUT_DIR)
	$(CC) $(CFLAGS) -Iinclude $< $(LIB_A) -o $@ $(LDFLAGS)

$(TEST_BIN): test/test_llvm_lite.c $(LIB_A) include/beaver_llvm_lite.h | $(OUT_DIR)
	$(CC) $(CFLAGS) -Iinclude $< $(LIB_A) -o $@ $(LDFLAGS)

test: $(TEST_BIN)
	./$(TEST_BIN)

clean:
	rm -rf $(OUT_DIR)
