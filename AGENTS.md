# AGENTS.md

Guidance for AI agents working in this repository.

## What this is

pyPlackettLuce is the Python port of the R package PlackettLuce by Heather
Turner, Ioannis Kosmidis, David Firth and Jacob van Etten. It is part of
the analysis layer of maniva (https://github.com/AgrDataSci/maniva), so
agents that cannot run R can analyse rankings in Python.

## Rules

- The R package is the reference implementation. Every function mirrors
  an R function, with dots in names turned into underscores.
- A change in behaviour needs a matching value from R. Add it to
  `tests/fixtures/make_fixtures.R`, rerun it, and test against
  `tests/fixtures/r_reference.json`. Never edit the JSON by hand.
- Tests mirror `tests/testthat` of the R package, one Python file per R
  file. Keep the test names close to the R ones.
- The code is GPL-3, as the R package it derives from.
- Write maniva and tricot in lowercase, always, also at the start of a
  sentence. tricot stands for triadic comparison of technology options.
- Maps use the Equal Earth projection (EPSG:8857).
- Work on the branch `claude-<github username>` and open a pull request.
  Do not merge it.
