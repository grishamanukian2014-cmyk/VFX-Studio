"""Release configuration tests use a tiny ZIP fixture, never a real installer."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
from configure_desktop_release import configure
from commerce.licenses import generate_keypair


class DesktopReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.folder=Path(self.temp.name)
        self.key=generate_keypair(self.folder/'private-TEST.pem')
        self.source=self.folder/'review.zip';self.output=self.folder/'configured.zip'
        with zipfile.ZipFile(self.source,'w') as archive:
            archive.writestr('VFX Studio AI Desktop/config/desktop-license.json','{}')
            archive.writestr('VFX Studio AI Desktop/VFX Studio AI Desktop.exe',b'EXPLICIT TEST FIXTURE, NOT AN EXECUTABLE')
            archive.writestr('VFX Studio AI Desktop/readme.txt',b'unchanged')
        self.original=self.source.read_bytes()

    def tearDown(self):self.temp.cleanup()

    def test_configuration_only_changes_public_license_file(self):
        result=configure(self.source,self.output,'https://studio.example.com',self.key)
        self.assertEqual(self.source.read_bytes(),self.original)
        with zipfile.ZipFile(self.output) as archive:
            config=json.loads(archive.read('VFX Studio AI Desktop/config/desktop-license.json'))
            self.assertEqual(config['public_key'],self.key)
            self.assertEqual(config['server_url'],'https://studio.example.com')
            self.assertFalse(config['allow_insecure_loopback'])
            self.assertEqual(archive.read('VFX Studio AI Desktop/readme.txt'),b'unchanged')
            self.assertFalse(any(name.endswith('.pem') for name in archive.namelist()))
        self.assertEqual(len(result['sha256']),64)

    def test_existing_output_and_invalid_origin_key_are_rejected(self):
        for origin,key in (('http://studio.example.com',self.key),('https://studio.example.com/path',self.key),('https://studio.example.com','short')):
            with self.assertRaises(ValueError):configure(self.source,self.output,origin,key)
        self.output.write_bytes(b'existing operator file')
        with self.assertRaises(ValueError):configure(self.source,self.output,'https://studio.example.com',self.key)
        self.assertEqual(self.output.read_bytes(),b'existing operator file')

    def test_exclusive_creation_race_never_deletes_a_foreign_file(self):
        actual_zip=zipfile.ZipFile
        def raced(file,mode='r',*args,**kwargs):
            if Path(file)==self.output and mode=='x':
                self.output.write_bytes(b'created by another process')
                raise FileExistsError(str(file))
            return actual_zip(file,mode,*args,**kwargs)
        with patch('configure_desktop_release.zipfile.ZipFile',side_effect=raced):
            with self.assertRaises(FileExistsError):configure(self.source,self.output,'https://studio.example.com',self.key)
        self.assertEqual(self.output.read_bytes(),b'created by another process')


if __name__=='__main__':unittest.main()
