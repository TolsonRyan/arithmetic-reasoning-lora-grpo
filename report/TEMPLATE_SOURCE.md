# Report build

The paper uses the unmodified AAAI 2026 style and BibTeX files from [Project 1](https://github.com/TolsonRyan/cifar10-resnet-architecture-challenge/tree/main/report) in draft mode. The author block follows that course report. The original template authors retain their rights.

| File | Project 1 Git blob |
|---|---|
| aaai2026.sty | 989b761198b6d142da3372a06e032fd8979972e3 |
| aaai2026.bst | bc73330ee79240ca69f8bd439f2230e46b555250 |

Run the following commands from the repository root with Tectonic installed. The first build may download TeX packages. Both vector figures are included.

~~~sh
mkdir build
tectonic -X compile --outdir build report/main.tex
~~~

The result is build/main.pdf. The reviewed version is [report.pdf](report.pdf). The arithmetic examples in Table 6 are short excerpts from the course report. The underlying datasets and full transcripts require authorized access.
