"""Shared test doubles. Not collected by pytest (name doesn't match test_*.py)."""


class FakeResponse:
    def __init__(self, json_data, status_code=200, raise_exc=None):
        self._json_data = json_data
        self.status_code = status_code
        self._raise_exc = raise_exc

    def raise_for_status(self):
        if self._raise_exc:
            raise self._raise_exc

    def json(self):
        return self._json_data
