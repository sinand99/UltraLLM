# CUDA Graph Integration Guide

## Overview

This document describes how to integrate CUDA Graph capture/replay into the forward pass.

## Architecture

The graph infrastructure consists of:
1. `GraphRegistry` - manages captured graphs keyed by (phase, n_tokens)
2. `CapturedGraph` - single captured graph with launch/wait methods
3. `GraphState` - per-pass state tracking capture/replay decisions

## Integration Pattern

### 1. Initialize Graph State

At the start of each forward pass:
```cpp
#include "graph_state.h"

void forward_run(...) {
    // Determine phase and token count
    GraphPhase phase = (T == 1) ? GraphPhase::Decode : GraphPhase::Prefill;
    init_graph_state(phase, T);
    
    // ... rest of forward_run
}