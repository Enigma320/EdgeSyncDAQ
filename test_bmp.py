import os

def print_directory_tree(startpath):
    # Folders and files to ignore to keep the output clean
    ignore_dirs = {'.git', '__pycache__', '.idea', '.vscode', 'venv', 'env', 'node_modules', 'data', 'state'}
    ignore_exts = {'.pyc', '.log', '.mp4', '.jpg', '.jpeg', '.png', '.csv', '.lock'}
    
    for root, dirs, files in os.walk(startpath):
        # Remove ignored directories from the list so os.walk doesn't traverse them
        dirs[:] = [d for d in dirs if d not in ignore_dirs]
        
        # Calculate indentation level
        level = root.replace(startpath, '').count(os.sep)
        indent = '│   ' * level
        basename = os.path.basename(root)
        
        # Print the folder name
        if level == 0:
            print(f'{basename}/')
        else:
            print(f'{indent[:-4]}├── {basename}/')
            
        # Print files inside the folder
        subindent = '│   ' * (level + 1)
        for f in files:
            if os.path.splitext(f)[1] not in ignore_exts:
                print(f'{subindent[:-4]}├── {f}')

if __name__ == '__main__':
    # You can change '.' to a specific subfolder if you only want to print a part of your project
    print_directory_tree('.')