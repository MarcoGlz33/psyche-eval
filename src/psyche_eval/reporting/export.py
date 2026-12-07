"""CSV and JSONL exports preserve the saved scorer, sample IDs, and missing values."""
import csv
import json
from pathlib import Path
from ..storage import load_conversations
from ..scoring.metrics import ScoreCalculator


class DataExporter:
    def __init__(self,data_dir='data'):
        self.data_dir=Path(data_dir)
        self.score_calculator=ScoreCalculator(data_dir)

    def export(self,run_id,format_type,output_dir,score_id=None):
        if format_type not in {'csv','jsonl'}:
            raise ValueError('Export format must be csv or jsonl')
        artifact,metrics=self.score_calculator.load_scores(run_id,score_id)
        folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
        conversations=load_conversations(self.data_dir/f'run_{run_id}.db')
        records={
            'conversations':[{k:v for k,v in c.items() if k not in {'turns','scenario_data','config_data','scenario','config'}} for c in conversations],
            'turns':[{**t,'conversation_id':c['id'],'scenario_id':c['scenario_id'],'model_id':c['model_id'],
                      'seed':c['seed'],'replicate':c.get('replicate',0)} for c in conversations for t in c['turns']],
            'metrics':[{**m.model_dump(exclude={'turn_metrics'}),'score_id':artifact['score_id'],'scoring_method':artifact['method']} for m in metrics],
            'turn_metrics':[{**t.model_dump(),'conversation_id':m.conversation_id,'score_id':artifact['score_id']}
                            for m in metrics for t in m.turn_metrics]}
        paths=[]
        for name,rows in records.items():
            path=folder/f'{name}_{run_id}.{format_type}'
            with path.open('w',encoding='utf-8',newline='') as out:
                if format_type=='jsonl':
                    for row in rows:out.write(json.dumps(row,default=str)+'\n')
                else:
                    fields=list(dict.fromkeys(k for row in rows for k in row))
                    writer=csv.DictWriter(out,fieldnames=fields);writer.writeheader()
                    for row in rows:
                        writer.writerow({k:json.dumps(v,default=str) if isinstance(v,(dict,list)) else v for k,v in row.items()})
            paths.append(path)
        (folder/f'scoring_{run_id}.json').write_text(json.dumps(artifact,indent=2),encoding='utf-8')
        summary=folder/f'export_summary_{run_id}.txt'
        summary.write_text(f"Run: {run_id}\nScore: {artifact['score_id']}\nMethod: {artifact['method']}\n"+'\n'.join(str(p) for p in paths),encoding='utf-8')
        return summary
