"""Optional local GPU research adapter, not a public endpoint.
Uses the upstream pretrained model; restricted to benign oxide research.
Requires a separately installed MatterGen environment and license review.
"""
import argparse,subprocess,shutil
from pathlib import Path
ALLOWED={'Si-O','Mg-O','Al-O'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--system',choices=sorted(ALLOWED),default='Si-O');p.add_argument('--output',default='artifacts/mattergen');p.add_argument('--batch',type=int,choices=[1,2,4],default=1);a=p.parse_args()
    exe=shutil.which('mattergen-generate')
    if not exe:raise SystemExit('Install upstream MatterGen in a separate GPU environment first; no weights are bundled.')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    subprocess.run([exe,str(out),'--pretrained-name=chemical_system_energy_above_hull','--batch_size='+str(a.batch),'--properties_to_condition_on='+repr({'energy_above_hull':.05,'chemical_system':a.system}),'--diffusion_guidance_factor=2.0'],check=True)
    print('Research-only generated structures; independent stability, feasibility and novelty validation required.')
