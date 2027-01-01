"""Generate actual schema 2.0 examples on a synthetic development dataset."""
import json
from pathlib import Path
import pandas as pd
from splitshiftlab import ProtocolSpec, preflight_group_protocol, split_from_certificate


def main():
    root = Path('out/v020_demo'); root.mkdir(parents=True,exist_ok=True)
    df = pd.DataFrame([(f'P{i}',label) for i in range(6) for label in ([0]*5 if i<3 else [1]*5)],columns=['subject','label'])
    df.to_csv(root/'development.csv',index=False)
    df = pd.read_csv(root/'development.csv')
    spec = ProtocolSpec(target='label',group_col='subject',test_size=.5,min_class_support=2)
    for budget in (1,2,19,20):
        report=preflight_group_protocol(df,spec,max_class_allocations=budget)
        (root/f'budget_{budget}.json').write_text(json.dumps(report,indent=2)+'\n')
        if budget==2:
            split=split_from_certificate(df,spec,report)
            (root/'certificate_split.json').write_text(json.dumps(split.to_dict(),indent=2)+'\n')
        print(budget,report['status'],report['search']['enumeration_candidates_examined'],report['search']['physical_batch_candidates'])
    report=preflight_group_protocol(df,ProtocolSpec(target='label',group_col='subject',test_size=.5,min_class_support=8))
    (root/'infeasible.json').write_text(json.dumps(report,indent=2)+'\n')
    assert report['status']=='infeasible'

if __name__=='__main__': main()
