import json
import os
import re

import chardet
import string

from PIL import Image


def is_garbled(text, encoding_threshold=0.7, printable_threshold=0.7):
    """检测文本是否包含乱码"""
    if not text.strip():
        return False  # 空行不算乱码

    # 方法1：编码检测
    try:
        result = chardet.detect(text.encode())
        if result['confidence'] < encoding_threshold:
            return True
    except:
        pass

    # 方法2：可打印字符检测
    printable_chars = set(string.printable)
    printable_count = sum(1 for char in text if char in printable_chars or char.isspace())
    if len(text) > 0 and (printable_count / len(text)) < printable_threshold:
        return True

    return False


def check_txt_file(file_path):
    """检查单个TXT文件是否有乱码"""
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
            url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
            hashtag_pattern = r'(?<!\S)#(\w+)'
            username_pattern = r'\S*@\S+'
            # 去除 URL 和表情符号
            content_without_urls = re.sub(url_pattern, '', content)
            content_without_username = re.sub(username_pattern, '', content_without_urls)
            content_cleaned = re.sub(hashtag_pattern, r'\1', content_without_username)
            # 移除多余的空格
            content_cleaned = re.sub(r'\s+', ' ', content_cleaned).strip()
            return is_garbled(content_cleaned)
    except Exception as e:
        print(f"Error reading {file_path}: {str(e)}")
        return True  # 如果读取失败，视为乱码文件

def is_image_corrupted(image_path):
    """检查图像文件是否损坏"""
    try:
        with Image.open(image_path).convert("RGB") as img:
            img.verify()  # 验证图像文件的完整性
        return False  # 图像未损坏
    except (IOError, SyntaxError) as e:
        print(f"Corrupted image detected: {image_path} - {e}")
        return True  # 图像损坏

def clean_garbled_files(path, input_json, output_json):
    """主函数：清理JSON列表中的乱码文件和损坏的图像文件"""
    # 读取原始JSON文件
    with open(input_json, 'r', encoding='utf-8') as f:
        file_list = json.load(f)

    # 检查每个TXT文件和对应的图像文件
    clean_list = []
    total_files = len(file_list)
    removed_count = 0

    for i, filename in enumerate(file_list, 1):
        data_dir = os.path.expanduser(path)
        txt_path = os.path.join(data_dir, f"{filename}.txt")
        img_path = os.path.join(data_dir, f"{filename}.jpg")

        remove_flag = False

        # ──────────────────────────────────── 检查文本 ────────────────────────────────────
        if not os.path.exists(txt_path):
            print(f"Text file not found: {txt_path} - Skipping")
            remove_flag = True
        elif check_txt_file(txt_path):
            print(f"Removing garbled text file: {filename} ({i}/{total_files})")
            remove_flag = True

        # ──────────────────────────────────── 检查图像 ────────────────────────────────────
        if not os.path.exists(img_path):
            print(f"Image file not found: {img_path} - Skipping")
            remove_flag = True
        elif is_image_corrupted(img_path):
            print(f"Removing corrupted image file: {filename} ({i}/{total_files})")
            remove_flag = True

        if not remove_flag:
            clean_list.append(filename)
            print(f"Keeping clean file: {filename} ({i}/{total_files})")
        else:
            removed_count += 1

    # 保存清理后的列表
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(clean_list, f, ensure_ascii=False, indent=4)

    print(f"\nProcessing complete!")
    print(f"Original files: {total_files}")
    print(f"Removed files: {removed_count}")
    print(f"Remaining files: {len(clean_list)}")
    print(f"Clean list saved to: {output_json}")

if __name__ == '__main__':
    path = "~/Dataset/MVSA-multiple/data"
    input_json = 'dataset/mvsam/test.json'  # 你的原始JSON文件
    output_json = 'dataset/mvsam/test_clear.json'  # 清理后的输出文件

    clean_garbled_files(path, input_json, output_json)
