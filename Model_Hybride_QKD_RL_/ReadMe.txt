                       STEPS IN COLAB

# Step 1: Upload these 5 files to your Colab session:
   qkd_env.py
   vqc_policy.py
   vqc_final.pt
   cls_final.pt
   evaluate_only.py

# Step 2: Install dependencies
!pip install pennylane torch numpy scipy matplotlib gymnasium

# Step 3: Run evaluation only (no training)
!python evaluate_only.py



                   EXPLANATION OF STEPS

Step 1: Mount Google Drive (best if files are already in Drive):

{
from google.colab import drive
drive.mount('/content/drive')


                       }

 Step 2: Run to upload all 5-files and change the path to the file location on the drive:

{

import shutil, os

# Change this path to wherever you saved the files in your Drive
src = '/content/drive/MyDrive/qkd_files'   # ← update this

for f in ['qkd_env.py', 'vqc_policy.py', 'vqc_final.pt',
          'cls_final.pt', 'evaluate_only.py']:
    shutil.copy(f'{src}/{f}', f'/content/{f}')
    print(f'Copied {f}')
                                          }


Step 3: Install dependences

{
# Install dependencies
!pip install pennylane torch numpy scipy matplotlib gymnasium  

                             }


Step 4: Run Evaluation

{
os.chdir('/content')
!python evaluate_only.py

                       }