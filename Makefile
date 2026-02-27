# deepeval-go Makefile
# Workaround: GOROOT in ~/.config/go/env points to goenv 1.23.5 but we use
# asdf golang 1.25.5. Override GOROOT for all go commands here.

GO      := $(HOME)/.asdf/installs/golang/1.25.5/go/bin/go
GOROOT  := $(HOME)/.asdf/installs/golang/1.25.5/go
export GOROOT

.PHONY: test test-race test-verbose lint build clean

## test: run all tests
test:
	$(GO) test ./...

## test-race: run all tests with race detector
test-race:
	$(GO) test -race -count=1 ./...

## test-verbose: run all tests with verbose output
test-verbose:
	$(GO) test -v -race -count=1 ./...

## test-phase1: Phase 1 gate — core types and interfaces
test-phase1:
	$(GO) test ./testcase/... ./models/... ./metrics/... ./evaluate/... ./dataset/...

## test-phase2: Phase 2 gate — digital twins
test-phase2: test-phase1
	$(GO) test ./testutil/...

## test-phase3: Phase 3 gate — non-LLM metrics
test-phase3: test-phase2
	$(GO) test ./metrics/exactmatch/... ./metrics/patternmatch/...

## test-phase4: Phase 4 gate — GEval
test-phase4: test-phase3
	$(GO) test ./metrics/geval/...

## test-phase5: Phase 5 gate — RAG metrics
test-phase5: test-phase4
	$(GO) test ./metrics/rag/...

## test-live: run tests that require a real LLM (needs OPENAI_API_KEY)
test-live:
	$(GO) test -v -race -run "^TestLive" ./...

## build: compile the module (no output binary, just check for errors)
build:
	$(GO) build ./...

## lint: run go vet
lint:
	$(GO) vet ./...

## clean: remove build artifacts and test cache
clean:
	$(GO) clean -testcache
