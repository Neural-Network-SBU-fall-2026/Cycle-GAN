PDFLATEX ?= pdflatex
TEXFLAGS = -interaction=nonstopmode -halt-on-error -file-line-error -no-shell-escape
REPORT = ../Reports/Sajjad_Ranjbar_Yazdi_405522012_CycleGAN_DRAFT.pdf

.PHONY: all clean

all:
	mkdir -p .build ../Reports
	$(PDFLATEX) $(TEXFLAGS) -output-directory=.build report.tex
	$(PDFLATEX) $(TEXFLAGS) -output-directory=.build report.tex
	cp .build/report.pdf $(REPORT)

clean:
	rm -rf -- .build
