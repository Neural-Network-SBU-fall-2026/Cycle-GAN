PDFLATEX ?= pdflatex
TEXFLAGS = -interaction=nonstopmode -halt-on-error -file-line-error -no-shell-escape
REPORT = Sajjad_Ranjbar_Yazdi_405522012.pdf
FIGURES = $(wildcard figures/*)

.PHONY: all clean

all: $(REPORT)

$(REPORT): report.tex results.tex $(FIGURES)
	mkdir -p .build
	$(PDFLATEX) $(TEXFLAGS) -output-directory=.build report.tex
	$(PDFLATEX) $(TEXFLAGS) -output-directory=.build report.tex
	cp .build/report.pdf "$@"

clean:
	rm -rf -- .build
