PDFLATEX ?= pdflatex
TEXFLAGS = -interaction=nonstopmode -halt-on-error -file-line-error -no-shell-escape

.PHONY: all clean

all:
	mkdir -p .build ../Reports
	$(PDFLATEX) $(TEXFLAGS) -output-directory=.build report.tex
	$(PDFLATEX) $(TEXFLAGS) -output-directory=.build report.tex
	$(PDFLATEX) $(TEXFLAGS) -output-directory=.build theory.tex
	$(PDFLATEX) $(TEXFLAGS) -output-directory=.build theory.tex
	cp .build/report.pdf ../Reports/project-report.pdf
	cp .build/theory.pdf ../Reports/theory-answers.pdf

clean:
	rm -rf -- .build
