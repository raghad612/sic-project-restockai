"""Natural-language What-If Scenario Simulator (Level 1: inventory only).

Isolated add-on. It only READS existing project code (src.decision, src.evaluate) and never
modifies forecasts, models, saved outputs or other modules.

Flow:  question -> LLM reading (rules as backstop) -> grounding + validation in Python
       -> T19 recommend_orders -> original vs simulated comparison
       -> LLM-written explanation (numbers inserted and checked by Python; template fallback).

Every order quantity comes from src.decision.recommend_orders. The LLM never calculates numbers.
"""
