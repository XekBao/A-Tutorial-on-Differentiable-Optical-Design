"""Experiment 15. Keep the Experiment 14 optical path and vary control density."""
import json
from pathlib import Path
import torch
from run_basis import Reference, Builder, bench, COLUMNS


def run():
    torch.set_num_threads(1)
    result = dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  columns=COLUMNS,cases=[])
    for size,samples in [(k,None) for k in (16,32,64,128,256,512)]+[(256,1024)]:
        builder = Builder('cuda',size,samples)
        for factor in (1,4):
            print('grid',size,'factor',factor,flush=True)
            row = bench(Reference('asphere',factor=factor),builder,profile=True)
            result.setdefault('control' if samples else 'cases',[]).append(row)
            Path(__file__).with_name('density_results.json').write_text(
                json.dumps(result,allow_nan=False),encoding='utf8')
        del builder


if __name__=='__main__':
    run()
