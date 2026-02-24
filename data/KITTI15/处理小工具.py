import os

def process_file_inplace(filename):
    # 创建临时文件
    temp_filename = filename + '.tmp'
    
    with open(filename, 'r') as f_in, open(temp_filename, 'w') as f_out:
        for line in f_in:
            # 写入原始行
            f_out.write(line)
            
            # 处理行内容，将_10替换为_11
            new_line = line.replace('_10.', '_11.').replace('_10.txt', '_11.txt')
            
            # 写入新行
            f_out.write(new_line)
    
    # 替换原文件
    os.replace(temp_filename, filename)

# 使用示例
input_filename = 'kitti15_train360_with_seglabel.txt'  # 替换为您的文件名
process_file_inplace(input_filename)
print(f"处理完成！原文件已更新")