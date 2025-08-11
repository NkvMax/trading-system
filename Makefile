# Makefile (project root)
SHELL := bash

# 			Defaults
ASSET   ?= ETH-USD
START   ?= 2018-01-01
PHASE   ?= bear_weak_fixed
MODEL   ?= xgb_model
TASK    ?= cls
HORIZON ?= 3
TRIALS  ?= 60
JOBS    ?= 1
SPLITS  ?= 4
FORCE   ?= 0
TIMEOUT ?= # e.g. TIMEOUT=3600

POETRY ?= poetry
CLI    := $(POETRY) run python -m tsroot.cli

# Detect a positional asset goal (e.g., BTC-USD, BTC-USDT, etc.)
POS_ASSET := $(firstword $(filter %-USD %-USDT %-USDC,$(MAKECMDGOALS)))
# Always override ASSET if a positional asset was provided
ifneq ($(POS_ASSET),)
  override ASSET := $(POS_ASSET)
endif

# Enumerate available assets from configs/*.yaml (strip folder and extension)
AVAILABLE_ASSETS := $(sort $(patsubst configs/%.yaml,%,$(wildcard configs/*.yaml)))

.PHONY: help doctor all require-config data features phases train clean %-USD %-USDT %-USDC
.DEFAULT_GOAL := help

# Optional flags
ifdef TIMEOUT
  TIMEOUT_ARG := --timeout $(TIMEOUT)
endif
ifeq ($(FORCE),1)
  FORCE_ARG := --force-train
endif

help:
	@echo ""
	@echo "Targets:"
	@echo "  make all [ASSET=ETH-USD] [START=YYYY-MM-DD] [PHASE=...] [MODEL=...] ..."
	@echo "  make data       # build-dataset"
	@echo "  make features   # make-features"
	@echo "  make phases     # market-phases"
	@echo "  make train      # train-ml (Optuna + backtest)"
	@echo "  make doctor     # environment check"
	@echo "  make clean      # remove artifacts (models/, logs/)"
	@echo ""
	@echo "Short forms:"
	@echo "  make ETH-USD     -> make all ASSET=ETH-USD"
	@echo "  make all ETH-USD -> same (no double run)"
	@echo ""
	@echo "Note: if configs/<ASSET>.yaml is missing, the command will fail and list supported assets."
	@echo "Currently available: $(AVAILABLE_ASSETS)"

doctor:
	@which $(POETRY) >/dev/null || (echo "[doctor] 'poetry' not found" && exit 127)
	@$(POETRY) --version
	@$(CLI) --help >/dev/null && echo "[doctor] tsroot.cli OK" || (echo "[doctor] tsroot.cli NOT found" && exit 1)

# Fail fast if there is no per-asset config
require-config:
	@if [ ! -f "configs/$(ASSET).yaml" ]; then \
	  echo "[ERROR] Missing config: configs/$(ASSET).yaml"; \
	  echo "[INFO ] Available assets (from configs/*.yaml):"; \
	  if [ -z "$(AVAILABLE_ASSETS)" ]; then \
	    echo "  (none found)"; \
	  else \
	    for a in $(AVAILABLE_ASSETS); do echo "  - $$a"; done; \
	  fi; \
	  echo "[HINT ] Add a hand-tuned configs/$(ASSET).yaml before running."; \
	  exit 2; \
	fi

# Pipeline steps
data: require-config
	@echo "[data] ASSET=$(ASSET) START=$(START)"
	$(CLI) build-dataset $(ASSET) --start $(START)

features: require-config
	@echo "[features] ASSET=$(ASSET)"
	$(CLI) make-features $(ASSET)

phases: require-config
	@echo "[phases] ASSET=$(ASSET)"
	$(CLI) market-phases $(ASSET)

train: require-config
	@echo "[train] ASSET=$(ASSET) PHASE=$(PHASE) MODEL=$(MODEL) TASK=$(TASK)"
	$(CLI) train-ml \
	  --asset $(ASSET) --phase $(PHASE) \
	  --model $(MODEL) --task $(TASK) --horizon $(HORIZON) \
	  --trials $(TRIALS) --jobs $(JOBS) --splits $(SPLITS) \
	  $(FORCE_ARG) $(TIMEOUT_ARG)

# Run all steps in order (guarded by require-config)
all:
	@$(MAKE) require-config ASSET=$(ASSET)
	@$(MAKE) data     ASSET=$(ASSET) START=$(START)
	@$(MAKE) features ASSET=$(ASSET)
	@$(MAKE) phases   ASSET=$(ASSET)
	@$(MAKE) train    ASSET=$(ASSET) PHASE=$(PHASE) MODEL=$(MODEL) TASK=$(TASK) \
	                   HORIZON=$(HORIZON) TRIALS=$(TRIALS) JOBS=$(JOBS) SPLITS=$(SPLITS) \
	                   FORCE=$(FORCE) TIMEOUT=$(TIMEOUT)

# Positional convenience:
# - "make BTC-USD" == "make all ASSET=BTC-USD"
# - Avoid a second run if user already wrote "make all BTC-USD"
%-USD %-USDT %-USDC:
ifneq ($(filter all,$(MAKECMDGOALS)),)
	@true
else
	@$(MAKE) all ASSET=$@
endif

clean:
	@echo "[clean] removing models/ and logs/…"
	@rm -rf models/* logs/* || true

