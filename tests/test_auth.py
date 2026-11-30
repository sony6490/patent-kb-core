import sys
import unittest
from fastapi.testclient import TestClient
from patentkb.main import app
from patentkb import config

class TestAuthAndRemote(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.orig_cfg = config.load_config()

    def tearDown(self):
        config.save_config(self.orig_cfg)

    def test_no_token_allows_access(self):
        cfg = dict(self.orig_cfg)
        cfg["server"]["auth_token"] = ""
        config.save_config(cfg)
        res = self.client.get("/api/wizard/status")
        self.assertEqual(res.status_code, 200)

    def test_local_host_always_allowed_even_with_token(self):
        cfg = dict(self.orig_cfg)
        cfg["server"]["auth_token"] = "secret123"
        config.save_config(cfg)
        # client 默认为 testclient/127.0.0.1，应被白名单直接放行
        res = self.client.get("/api/wizard/status")
        self.assertEqual(res.status_code, 200)

    def test_remote_token_blocks_unauthorized(self):
        cfg = dict(self.orig_cfg)
        cfg["server"]["auth_token"] = "secret123"
        config.save_config(cfg)
        # 模拟远程客户端 IP (例如 100.68.46.99)
        remote_client = TestClient(app, client=("100.68.46.99", 50000))
        res = remote_client.get("/api/wizard/status")
        self.assertEqual(res.status_code, 401)
        self.assertIn("未授权", res.text)

    def test_remote_token_via_header_success(self):
        cfg = dict(self.orig_cfg)
        cfg["server"]["auth_token"] = "secret123"
        config.save_config(cfg)
        remote_client = TestClient(app, client=("100.68.46.99", 50000))
        res = remote_client.get("/api/wizard/status", headers={"Authorization": "Bearer secret123"})
        self.assertEqual(res.status_code, 200)

    def test_remote_token_via_query_param_success(self):
        cfg = dict(self.orig_cfg)
        cfg["server"]["auth_token"] = "secret123"
        config.save_config(cfg)
        remote_client = TestClient(app, client=("100.68.46.99", 50000))
        res = remote_client.get("/api/wizard/status?token=secret123")
        self.assertEqual(res.status_code, 200)

    def test_role_local_is_admin(self):
        res = self.client.get("/api/auth/role")
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.json().get("is_admin"))

    def test_role_remote_with_master_is_admin(self):
        cfg = dict(self.orig_cfg)
        cfg["server"]["auth_token"] = "secret123"
        config.save_config(cfg)
        remote_client = TestClient(app, client=("100.68.46.99", 50000))
        res = remote_client.get("/api/auth/role?token=secret123")
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.json().get("is_admin"))

    def test_role_remote_device_is_not_admin(self):
        from patentkb import db
        dev = db.add_device("测试访客", "pkb_guest_token_123", "测试")
        try:
            remote_client = TestClient(app, client=("100.68.46.99", 50000))
            res = remote_client.get("/api/auth/role?token=pkb_guest_token_123")
            self.assertEqual(res.status_code, 200)
            data = res.json()
            self.assertFalse(data.get("is_admin"))
            self.assertEqual(data.get("device_name"), "测试访客")

            # 普通设备访问设置接口应被 403 拦截
            cfg_res = remote_client.get("/api/config?token=pkb_guest_token_123")
            self.assertEqual(cfg_res.status_code, 403)
            self.assertFalse(cfg_res.json().get("is_admin"))
        finally:
            db.delete_device(dev["id"])

if __name__ == "__main__":
    unittest.main()
