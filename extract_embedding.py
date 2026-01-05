import os
import cv2
import torch
import imageio
import numpy as np
import torch.nn.functional as F
import sys
import face_alignment
from pretrained_models.EMOPortraits.notebooks.infer import InferenceWrapper as EPInferenceWrapper
sys.path.append("XXX/TexAvatars-EMO/pretrained_models/EMOPortraits/")
sys.path.append("XXX/TexAvatars-EMO/pretrained_models/EMOPortraits/face_detection")
sys.path.append("XXX/TexAvatars-EMO/pretrained_models/EMOPortraits/face_parsing")
sys.path.append("XXX/TexAvatars-EMO/pretrained_models/EMOPortraits/roi_tanh_warping")

fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, flip_input=False, dtype=torch.bfloat16, device='cuda')

project_dir = '"XXX/TexAvatars-EMO/pretrained_models/EMOPortraits'
args_overwrite = {'l1_vol_rgb': 0}
EP = EPInferenceWrapper(experiment_name='Retrain_with_17_V1_New_rand_MM_SEC_4_drop_02_stm_10_CV_05_1_1', 
                        model_file_name='328_model.pth',
                        use_gpu=False, project_dir=project_dir, folder='snapshots/logs', 
                        state_dict=None, args_overwrite=args_overwrite, 
                        pose_momentum=0.1, print_model=False, print_params=True)


for model in [EP.model.face_idt.net, EP.model.head_pose_regressor.net, EP.model.expression_embedder_nw]:
    model.to("cuda").eval()
    model.requires_grad_(False)


def crop_face(image, landmarks):
    left_eye, right_eye, mouth = landmarks[36], landmarks[45], landmarks[48]
    center_x = int((left_eye[0] + right_eye[0] + mouth[0]) / 3)
    center_y = int((left_eye[1] + right_eye[1] + mouth[1]) / 3)

    crop_size = 512
    x1, y1 = max(0, center_x - crop_size // 2), max(0, center_y - crop_size // 2)
    x2, y2 = min(image.shape[1], center_x + crop_size // 2), min(image.shape[0], center_y + crop_size // 2)
    cropped = image[y1:y2, x1:x2]
    cropped = cv2.resize(cropped, (512, 512))
    return cropped

def extract_and_save_features(image_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    preds = fa.get_landmarks_from_directory(image_dir)

    for img_name in sorted(os.listdir(image_dir)):
        img_path = os.path.join(image_dir, img_name)
        if not (img_path.endswith('.jpg') or img_path.endswith('.png')):
            continue

        base_name = os.path.splitext(img_name)[0] 
        parts = base_name.split('_')
        if len(parts) != 2 or parts[1] != '08':
            continue

        frame_id = parts[0]

        if img_path not in preds:
            print(f"[SKIP] No face found in {img_name}")
            continue

        image = cv2.imread(img_path)
        landmarks = preds[img_path][0]
        cropped = crop_face(image, landmarks)

        tensor_img = torch.tensor(cropped, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to("cuda")
        tensor_img = tensor_img / 2 + 1 / 2

        with torch.no_grad():
            feature = EP.forward_trainable(tensor_img)  # (1, D)

        output_path = os.path.join(output_dir, f"{frame_id}.npy")
        np.save(output_path, feature.squeeze(0).cpu().numpy())
        print(f"[SAVE] to {output_path}")


        del tensor_img, feature
        torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--base_path', type=str, default='/home/nas4_dataset/3D/GaussianAvatars/NeRSemble-V1-VHAP/export/', help='Base path of the processed NeRSemble dataset')
    parser.add_argument('--id', type=str, default='074', help='ID of NeRSemble dataset to process')
    parser.add_argument('--seq_type', type=str, default='EMO-1', help='Sequence type of NeRSemble dataset to process')
    args = parser.parse_args()


    sequence_path = args.base_path + f'{args.id}_{args.seq_type}_v16_DS2-0.5x_lmkSTAR_teethV3_SMOOTH_offsetS_whiteBg_maskBelowLine'

    image_path = sequence_path + 'emo_emb'
    emb_save_path = sequence_path + 'images'

    extract_and_save_features(image_path, emb_save_path)
