"""Rerun specific scenarios functionality"""

from copy import deepcopy
from typing import List, Dict, Any
from ..runner.executor import EvaluationRunner
from ..scenarios.library import ScenarioLibrary


class ScenarioRerunner:
    """Rerun specific scenarios with given seeds and models"""
    
    def __init__(self, data_dir: str = "data"):
        self.runner = EvaluationRunner(data_dir=data_dir)
        self.library = ScenarioLibrary()
    
    def rerun_scenarios(self, config: Dict[str, Any], scenario_ids: List[str], 
                       seeds: List[int], models: List[str], run_name: str) -> str:
        """Rerun only specified scenarios with given seeds and models"""
        
        if not scenario_ids:
            raise ValueError("Select at least one scenario ID")
        modified_config = deepcopy(config)
        modified_config.update(models=models, seeds=seeds, run_name=run_name, scenario_ids=scenario_ids)
        run_id = self.runner.execute(modified_config)
        if not self.runner.verify_run(run_id):
            raise RuntimeError(f"Rerun {run_id} is incomplete; inspect coverage artifacts")
        return run_id
