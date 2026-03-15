#!/usr/bin/env python3

from is_sr_ann import run_tests, levels, ANNAgent

from ANN import setup

ann, _ = setup()

run_tests(levels, ANNAgent(ann))
