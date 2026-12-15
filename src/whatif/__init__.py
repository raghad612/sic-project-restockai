"""Natural-language What-If Scenario Simulator (Level 1: inventory only).

Isolated add-on. It only READS existing project code (src.decision, src.evaluate) and never
modifies forecasts, models, saved outputs or other modules.

Flow:  question -> interpret (LLM or rules) -> validate in Python -> T19 recommend_orders
       -> original vs simulated comparison -> explanation (template, optional LLM rewording).

Every order quantity comes from src.decision.recommend_orders. The LLM never calculates numbers.
"""
