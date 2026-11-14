"""Run the accepted fixed-resource S512 Prefill configuration.

Usage: python3 experiment/prefill_optimized.py --out experiment/my_prefill_run
Selection and frozen binary hashes live in the complete campaign directory.
"""
import argparse, json, runpy, sys
from pathlib import Path

E=Path(__file__).resolve().parent
P=E/'prefill_complete_20261113'

def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--out',type=Path,required=True)
 args=parser.parse_args()
 selection=P/'selected_config.json'
 if not selection.exists():
  parser.error('The complete campaign has not finished acceptance yet.')
 c=json.loads(selection.read_text());f=c['flags']
 flags=['--norm-gap',str(f['norm_gap']),'--norm-rows',str(f['norm_rows']),
        '--scatter-wave',str(f['scatter_wave']),'--share-width',str(f['share_width']),
        '--tile-n',str(c['config']['ffn_producer_tile_n'])]
 for enabled,flag in [(f['tiled_share'],'--tiled-share'),
                      (f.get('math_interleave',0),'--math-interleave'),
                      (c['config'].get('prefill_vector_spread',False),'--spread-vector'),
                      (c['config'].get('prefill_single_row_n',False),'--parallel-lm-head')]:
  if enabled:flags.append(flag)
 flags+=['--frozen-libs',str(E.parent/c['frozen_library_directory']),
         '--out',str(args.out),'--nonblocking','--packed-p','--band-stream',
         '--output-rows','16','--pin-first-a','--pin-input','--producer-overlap',
         '--rotate-resident','--output-pipeline']
 script=P/'run_variant.py'
 sys.path.insert(0,str(P))
 sys.argv=[str(script),*flags]
 runpy.run_path(str(script),run_name='__main__')

if __name__=='__main__':main()
