"""Persistent execution limits, separate from model requests and checkpoints."""
from copy import deepcopy
from pathlib import Path

from .configuration import read_json, save_json
from .resource_limits import normalize_resource_settings, system_resources


class ResourcePolicy:
    def __init__(self, data_dir, defaults=None):
        self.path = Path(data_dir) / 'resource-settings.json'
        value = defaults
        if self.path.exists():
            value = read_json(self.path)
            if not isinstance(value, dict):
                raise ValueError('Сохранённые настройки ресурсов повреждены: resource-settings.json')
        self._settings = self._validated(value)

    def _validated(self, value):
        settings = normalize_resource_settings(value).as_dict()
        system = system_resources()
        if settings['cpu_threads'] > system['logical_cpus']:
            raise ValueError(f"Доступно вычислительных потоков CPU: {system['logical_cpus']}.")
        if settings['cpu_percent'] < 100 and not system['cpu_limit_supported']:
            raise ValueError('Ограничение процента CPU не поддерживается этой системой.')
        if settings['ram_limit_gb'] and not system['ram_limit_supported']:
            raise ValueError('Ограничение резидентной RAM не поддерживается этой системой.')
        if settings['turbo_enabled'] and not system.get('turbo_supported', False):
            raise ValueError('Турбо требует поддержки Windows CPU rate control и мониторинга памяти.')
        total = system.get('total_ram_bytes')
        if total and settings['ram_limit_gb'] and settings['ram_limit_gb'] * 2**30 >= total - 2 * 2**20:
            raise ValueError('Лимит RAM должен быть меньше объёма физической памяти компьютера.')
        if settings['turbo_enabled'] and (not total or settings['turbo_reserve_gb'] * 2**30 >= total - 128 * 2**20):
            raise ValueError('Резерв памяти Турбо должен оставлять генерации хотя бы 128 МиБ физической памяти.')
        return settings

    def get(self):
        return deepcopy(self._settings)

    def update(self, value):
        settings = self._validated(value)
        save_json(self.path, settings)
        self._settings = settings
        return self.get()

    def status(self, active_job=None):
        return {'settings': self.get(), 'system': system_resources(), 'active_job': active_job}
