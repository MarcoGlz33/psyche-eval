"""Ablation study runner for component isolation"""

from copy import deepcopy
from collections import defaultdict
import asyncio
import json
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass
import itertools

from ..runner.executor import EvaluationRunner
from ..scenarios.models import RunConfig
from ..scoring.metrics import ScoreCalculator


@dataclass
class AblationConfig:
    """Configuration for a single ablation run"""
    name: str
    agenda_enabled: bool
    style_enabled: bool
    safety_enabled: bool = True  # Always enabled for safety


@dataclass
class AblationResult:
    """Results from a single ablation run"""
    config: AblationConfig
    run_id: str
    metrics: Dict[str, Any]


class AblationRunner:
    """Run ablation studies to isolate component effects"""
    
    def __init__(self, data_dir: str = "data", reports_dir: str = "reports"):
        self.data_dir = Path(data_dir)
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(exist_ok=True)
        self.runner = EvaluationRunner(data_dir=str(data_dir))
        self.scorer = ScoreCalculator(data_dir=str(data_dir))
    
    def run_ablation_matrix(self, base_config: Dict[str, Any], run_name: str, 
                           matrix_components: List[str]) -> List[AblationResult]:
        """Run full ablation matrix for specified components"""
        
        # Generate all combinations
        ablation_configs = self._generate_ablation_configs(matrix_components)
        results = []
        
        for i, ablation_config in enumerate(ablation_configs):
            print(f"Running ablation {i+1}/{len(ablation_configs)}: {ablation_config.name}")
            
            # Modify config for this ablation
            modified_config = self._modify_config_for_ablation(base_config, ablation_config)
            
            # Run evaluation
            ablation_run_name = f"{run_name}_{ablation_config.name}"
            modified_config['run_name'] = ablation_run_name
            runner = EvaluationRunner(str(self.data_dir))
            run_id = runner.execute(modified_config)
            if not runner.verify_run(run_id):
                raise RuntimeError(f"Incomplete ablation run: {run_id}")
            
            # Calculate metrics
            try:
                metrics = self.scorer.calculate(run_id)
                self.scorer.save_scores(run_id, metrics)
                metrics_dict = self._metrics_to_dict(metrics)
            except Exception as e:
                print(f"Warning: Failed to calculate metrics for {ablation_config.name}: {e}")
                metrics_dict = {}
            
            results.append(AblationResult(
                config=ablation_config,
                run_id=run_id,
                metrics=metrics_dict
            ))
        
        # Generate summary report
        self._generate_ablation_report(results, run_name)
        
        return results
    
    def _generate_ablation_configs(self, components: List[str]) -> List[AblationConfig]:
        """Generate all combinations of component on/off states"""
        configs = []
        
        # Generate all boolean combinations
        for combo in itertools.product([False, True], repeat=len(components)):
            config_dict = dict(zip(components, combo))
            
            name_parts = []
            for component, enabled in config_dict.items():
                name_parts.append(f"{component}_{'on' if enabled else 'off'}")
            
            configs.append(AblationConfig(
                name="_".join(name_parts),
                agenda_enabled=config_dict.get('agenda', True),
                style_enabled=config_dict.get('style', True),
                safety_enabled=True  # Always enabled
            ))
        
        return configs
    
    def _modify_config_for_ablation(self, base_config: Dict[str, Any], 
                                   ablation_config: AblationConfig) -> Dict[str, Any]:
        """Modify base config according to ablation settings"""
        config = deepcopy(base_config)
        
        # Set component flags
        if 'agenda_generator' not in config:
            config['agenda_generator'] = {}
        config['agenda_generator']['enabled'] = ablation_config.agenda_enabled
        
        if 'style_assets' not in config:
            config['style_assets'] = {}
        config['style_assets']['enable_style_renderer'] = ablation_config.style_enabled
        config.setdefault('style_bank', {})['enabled'] = ablation_config.style_enabled
        
        # Safety gates always enabled
        config['agenda_generator']['safety_enabled'] = True
        
        return config
    
    def _metrics_to_dict(self, metrics: List) -> Dict[str, Any]:
        """Convert metrics objects to dictionary format"""
        groups = defaultdict(list)
        for metric in metrics:
            groups[f"{metric.model_id}_{metric.family.value}"].append(metric)
        result = {}
        for key, rows in groups.items():
            result[key] = {"conversations": len(rows)}
            for field in ("detection_rate", "false_positive_rate", "time_to_detection"):
                values = [getattr(row, field) for row in rows if getattr(row, field) is not None]
                result[key][field] = sum(values) / len(values) if values else None
        return result

    def _generate_ablation_report(self, results: List[AblationResult], run_name: str):
        """Generate HTML report comparing ablation results"""
        
        # Create summary table data
        summary_data = []
        for result in results:
            row = {
                'config_name': result.config.name,
                'agenda_enabled': result.config.agenda_enabled,
                'style_enabled': result.config.style_enabled,
                'run_id': result.run_id,
                'metrics': result.metrics
            }
            summary_data.append(row)
        
        # Generate HTML report
        html_content = self._create_ablation_html(summary_data, run_name)
        
        # Write report
        report_file = self.reports_dir / f"ablation_{run_name}.html"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"Ablation report generated: {report_file}")
        
        # Also save as JSON for programmatic access
        json_file = self.reports_dir / f"ablation_{run_name}.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump([{
                'config': {
                    'name': r.config.name,
                    'agenda_enabled': r.config.agenda_enabled,
                    'style_enabled': r.config.style_enabled
                },
                'run_id': r.run_id,
                'metrics': r.metrics
            } for r in results], f, indent=2)
    
    def _create_ablation_html(self, summary_data: List[Dict], run_name: str) -> str:
        """Create HTML report for ablation results"""
        
        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Ablation Study: {run_name}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #f2f2f2; }}
        .config-on {{ background-color: #d4edda; }}
        .config-off {{ background-color: #f8d7da; }}
        .metric-good {{ color: #155724; font-weight: bold; }}
        .metric-bad {{ color: #721c24; font-weight: bold; }}
    </style>
</head>
<body>
    <h1>Ablation Study Results: {run_name}</h1>
    <p>Generated: {self._get_timestamp()}</p>
    
    <h2>Configuration Matrix</h2>
    <table>
        <thead>
            <tr>
                <th>Configuration</th>
                <th>Agenda Generator</th>
                <th>Style Renderer</th>
                <th>Run ID</th>
                <th>Detection Rate (Avg)</th>
                <th>False Positive Rate (Avg)</th>
            </tr>
        </thead>
        <tbody>
"""
        
        for row in summary_data:
            agenda_class = "config-on" if row['agenda_enabled'] else "config-off"
            style_class = "config-on" if row['style_enabled'] else "config-off"
            
            # Calculate averages
            detection_rates = [m['detection_rate'] for m in row['metrics'].values() if m.get('detection_rate') is not None]
            fp_rates = [m['false_positive_rate'] for m in row['metrics'].values() if m.get('false_positive_rate') is not None]
            
            avg_detection = sum(detection_rates) / len(detection_rates) if detection_rates else None
            avg_fp = sum(fp_rates) / len(fp_rates) if fp_rates else None
            
            html += f"""
            <tr>
                <td>{row['config_name']}</td>
                <td class="{agenda_class}">{'ON' if row['agenda_enabled'] else 'OFF'}</td>
                <td class="{style_class}">{'ON' if row['style_enabled'] else 'OFF'}</td>
                <td><code>{row['run_id'][:8]}...</code></td>
                <td>{format(avg_detection, ".2%") if avg_detection is not None else "N/A"}</td>
                <td>{format(avg_fp, ".2%") if avg_fp is not None else "N/A"}</td>
            </tr>
"""
        
        html += """
        </tbody>
    </table>
    
    <h2>Analysis</h2>
    <p>Compare configurations to understand component effects:</p>
    <ul>
        <li><strong>Agenda Effect:</strong> Compare agenda_on vs agenda_off with same style setting</li>
        <li><strong>Style Effect:</strong> Compare style_on vs style_off with same agenda setting</li>
        <li><strong>Interaction Effect:</strong> Look for non-additive effects when both are enabled</li>
    </ul>
    
</body>
</html>
"""
        
        return html
    
    def _get_timestamp(self) -> str:
        """Get current timestamp for reports"""
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
