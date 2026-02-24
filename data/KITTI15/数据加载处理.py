def add_label_path(input_file, output_file):
    with open(input_file, 'r') as f_in, open(output_file, 'w') as f_out:
        for line in f_in:
            # 移除行尾的换行符并分割各部分
            parts = line.strip().split()
            
            # 获取文件名部分（如000000_10.png）
            filename = parts[0].split('/')[-1]
            
            # 将.png替换为.txt得到label文件名
            label_filename = filename.replace('.png', '.txt')
            
            # 构建label路径
            label_path = f'training/seg_label/{label_filename}'
            
            # 将label路径添加到原行末尾
            new_line = ' '.join(parts + [label_path]) + '\n'
            
            # 写入新文件
            f_out.write(new_line)

# 使用示例
input_file = 'data/KITTI15/kitti15_train200.txt'
output_file = 'kitti15_train200_with_seglabel.txt'
add_label_path(input_file, output_file)
print(f'处理完成，结果已保存到 {output_file}')