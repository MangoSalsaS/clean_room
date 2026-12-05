"""Completion confidence intervals shared by evaluators and reports."""
import math


def completion_interval(successes, episodes):
    if episodes == 0:
        return [0.0, 0.0]
    rate = successes / episodes
    z = 1.96
    center = (rate + z*z/(2*episodes)) / (1 + z*z/episodes)
    margin = z*math.sqrt(rate*(1-rate)/episodes + z*z/(4*episodes*episodes)) / (1 + z*z/episodes)
    return [max(0.0, center-margin), min(1.0, center+margin)]
