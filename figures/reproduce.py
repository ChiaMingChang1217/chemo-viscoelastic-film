from pathlib import Path
import subprocess,sys,shutil
root=Path(__file__).resolve().parents[1]
for name in ['paper_figures_and_refinement.py','paper_mesh_and_fields.py','paper_labelled_plots.py','mrc_profile_differences.py']:
    subprocess.run([sys.executable,str(root/'launchers'/name)],check=True,cwd=root)
mapping={'2':'Fig2_cross_solver','3':'Fig3_response_maps','4':'Fig4_matched_profiles','5':'Fig6_computed_film_fields','6':'Fig5_memory_refinement','7':'Fig6_ml_holdout','S1':'Fig2_actual_mesh','S2':'FigS1_old_vs_expanded','S3':'FigS2_fields','S4':'FigS3_same_time','S5':'FigS4_rest_fields'}
for number,stem in mapping.items():
    source=root/('MRC_submission_20261211' if number=='4' else 'manuscript_20261211')/'figures'
    for ext in ['png','pdf','svg']:
        p=source/(stem+'.'+ext)
        if p.exists():shutil.copy2(p,root/'figures'/('Figure_'+number+'.'+ext))
print('Reproduced quantitative figures; no PDE solves launched.')
