#!/bin/bash

# 실행 시각으로 폴더 이름 생성
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_BASE="./output/$TIMESTAMP"

# 프레임 번호 입력 (기본값 00100)
FRAME=${1:-00100}

echo "======================================"
echo "실행 시각: $TIMESTAMP"
echo "프레임: $FRAME"
echo "출력 폴더: $OUTPUT_BASE"
echo "======================================"

for CAM in cam104 cam105 cam106; do
    INPUT="$HOME/frames_undistorted_$CAM/$FRAME.jpg"
    OUTPUT="$OUTPUT_BASE/$CAM"

    if [ ! -f "$INPUT" ]; then
        echo "[$CAM] 파일 없음: $INPUT → 스킵"
        continue
    fi

    echo "[$CAM] 처리 중..."
    python demo_human.py \
        --image_path "$INPUT" \
        --detector yolo_pose \
        --detector_model ./checkpoints/yolo/yolo11m-pose.pt \
        --hand_box_source yolo_pose \
        --camera_id $CAM \
        --no-visualize \
        --output_dir "$OUTPUT"
    echo "[$CAM] 완료 → $OUTPUT"
done

echo ""
echo "전체 완료! → $OUTPUT_BASE"
