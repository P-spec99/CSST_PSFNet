import yaml
import argparse
from typing import Any, Dict
import os
import logging
import sys
from typing import Optional, Union, Dict, Any
from logging.handlers import RotatingFileHandler

class ConfigNamespace:
    def __init__(self, d: Dict[str, Any]):
        for key, value in d.items():
            setattr(self, key, self._parse_value(value))

    def _parse_value(self, value: Any) -> Any:
        if isinstance(value, dict):
            return ConfigNamespace(value)
        elif isinstance(value, list):
            return [self._parse_value(v) for v in value]
        elif isinstance(value, str):
            try:
                if any(c in value.lower() for c in ['e', '.']):
                    return float(value)
                return int(value)
            except ValueError:
                return value
        return value

    def to_dict(self) -> Dict[str, Any]:
        result = {}
        for key, value in self.__dict__.items():
            if isinstance(value, ConfigNamespace):
                result[key] = value.to_dict()
            elif isinstance(value, list):
                result[key] = [v.to_dict() if isinstance(v, ConfigNamespace) else v for v in value]
            else:
                result[key] = value
        return result

    def __repr__(self):
        return repr(self.to_dict())

class ConfigLoader:
    def __init__(self, config_path: str):
        self.cfg = self._load_config(config_path)
        self._bind_top_level_keys()

    def _load_config(self, path: str) -> ConfigNamespace:
        with open(path, 'r') as f:
            return ConfigNamespace(yaml.safe_load(f))

    def _bind_top_level_keys(self):
        for key in self.cfg.__dict__:
            setattr(self, key, getattr(self.cfg, key))

    def print_config(self):
        self._print_recursive(self.cfg)

    def _print_recursive(self, obj: ConfigNamespace, indent: int = 0):
        indent_str = '  ' * indent
        for key, value in obj.__dict__.items():
            if isinstance(value, ConfigNamespace):
                print(f"{indent_str}{key}:")
                self._print_recursive(value, indent + 1)
            else:
                print(f"{indent_str}{key}: {value} ({type(value).__name__})")

    def apply_overrides(self, override_str: str):
        if not override_str:
            return

        overrides = dict(item.split("=") for item in override_str.split(","))
        for key, value in overrides.items():
            self._set_nested_key(self.cfg, key, yaml.safe_load(value))

    def _set_nested_key(self, root: ConfigNamespace, key_path: str, value: Any):
        keys = key_path.split(".")
        current = root
        for k in keys[:-1]:
            current = getattr(current, k)
        setattr(current, keys[-1], value)

def parse_args(mode: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="图像重建训练脚本" if mode == 'train' else "图像重建测试脚本"
    )
    parser.add_argument(
        "--config", 
        type=str, 
        required=True,
        help="配置文件路径，例如：configs/base_config.yaml"
    )
    parser.add_argument(
        "--override", 
        type=str, 
        default="",
        help="覆盖配置参数，格式：key1=value1,key2=value2"
    )
    return parser.parse_args()

def setup_logging(
    save_dir: str,
    log_file: str = 'training.log',
    console_level: Union[int, str] = logging.INFO,
    file_level: Union[int, str] = logging.DEBUG,
    max_bytes: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 5,
    fmt: Optional[Dict[str, str]] = None
) -> logging.Logger:
    default_formats = {
        'file': '%(asctime)s - %(name)s - %(levelname)s - %(message)s (%(filename)s:%(lineno)d)',
        'console': '%(levelname)s - %(message)s'
    }
    formats = fmt or default_formats

    os.makedirs(save_dir, exist_ok=True)
    log_path = os.path.join(save_dir, log_file)

    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)  

    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)

    try:
        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding='utf-8'
        )
        file_handler.setLevel(file_level)
        file_handler.setFormatter(logging.Formatter(formats['file']))
        logger.addHandler(file_handler)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(console_level)
        console_handler.setFormatter(logging.Formatter(formats['console']))
        logger.addHandler(console_handler)

        def handle_exception(exc_type, exc_value, exc_traceback):
            logger.error(
                "Uncaught exception",
                exc_info=(exc_type, exc_value, exc_traceback)
            )

        sys.excepthook = handle_exception

    except Exception as e:
        logging.basicConfig(level=logging.ERROR)
        logger.error(f"Failed to setup logging: {str(e)}")
        raise

    return logger


