.PHONY: all clean

all:
	latexmk
	cp LaporanInsight.pdf ../LaporanInsight.pdf

# Remove auxiliary build files while keeping the compiled PDF.
clean:
	latexmk -c
