import gdb
import yaml


def load_file_to_mem(filepath: str, address: int) -> None:
    with open(filepath, "rb") as f:
        content = f.read()

    inf = gdb.selected_inferior()
    inf.write_memory(address, content)


def read_yaml(yaml_path: str) -> dict:
    with open(yaml_path, 'r', encoding='utf-8') as f:
        content = yaml.safe_load(f)
    return content

def load_files_to_mem_by_yaml(yaml_path: str):
    yaml_content = read_yaml(yaml_path)
    for input_item in yaml_content['inputs']:
        