NVCC ?= nvcc
CUOBJDUMP ?= cuobjdump
.PHONY: all check clean
.DELETE_ON_ERROR:
all: check
probe: probe.cu Makefile
	$(NVCC) -std=c++17 -O3 -arch=sm_75 -Xptxas=-v $(NVCCFLAGS) $< -o $@ 2>ptxas.log || { cat ptxas.log; exit 1; }
check: probe
	$(CUOBJDUMP) --dump-resource-usage probe > resources.txt
	@awk '/REG:/{n++; if ($$0 !~ /STACK:0([[:space:]]|$$)/ || $$0 !~ /LOCAL:0([[:space:]]|$$)/) bad=1} END{exit (bad || n!=10)}' resources.txt
	@awk '/spill stores/{n++; if ($$0 !~ /0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads/ || $$0 ~ /[1-9][0-9]* bytes/) bad=1} END{exit (bad || n!=10)}' ptxas.log
	$(CUOBJDUMP) --dump-sass probe > sass.txt
clean:
	$(RM) probe ptxas.log resources.txt sass.txt
