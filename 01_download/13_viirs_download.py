#!/usr/bin/env python

# Recursive download of a LAADS DAAC folder, adapted from the LAADS download script. It needs
# Python 3: it verifies the server certificate and renames a file to its final name only when
# the download is complete. A failed urllib request is retried with curl.
#
# python 01_download/13_viirs_download.py \
#   -s "https://ladsweb.modaps.eosdis.nasa.gov/archive/allData/5200/VNP46A3/2017" \
#   -d "${PROJ_RAW_DATA_ROOT:?}/12_NTL/VNP46A3/2017"
# (the token is read from $EARTHDATA_TOKEN; -t TOK overrides it)
#
# One year per call: -d receives the contents of -s, here the <doy>/ folders
# of the H5 tiles that 15_viirs_monthly_to_1km.py reads (VNP46A4: the 001/
# folder that 14_viirs_annual_to_1km.py reads).
#
# Generate a token at https://urs.earthdata.nasa.gov/profile and export it:
#   export EARTHDATA_TOKEN=<your token>
# Never commit a token literal here. If a token is ever exposed, rotate it
# immediately at urs.earthdata.nasa.gov.
#

from __future__ import (division, print_function, absolute_import, unicode_literals)

import argparse
import os
import os.path
import shutil
import sys
import time

try:
    from StringIO import StringIO   # python2
except ImportError:
    from io import StringIO         # python3


################################################################################

# User agent sent with every request
USERAGENT = 'tis/download.py_1.0--' + sys.version.replace('\n','').replace('\r','')

# Fallback when the urllib request fails: fetch with curl
def getcURL(url, headers=None, out=None):
    import subprocess
    try:
        print('trying cURL', file=sys.stderr)
        # the headers (with the token) go to curl on stdin, not on its command line
        args = ['curl', '--fail', '-sS', '-L', '-b session', '--get', url, '--config', '-']
        config = ''.join('header = "%s: %s"\n' % (k, v) for (k, v) in headers.items()).encode()
        if out is None:
            result = subprocess.check_output(args, input=config)
            return result.decode('utf-8') if isinstance(result, bytes) else result
        else:
            subprocess.run(args, input=config, stdout=out, check=True)
    except subprocess.CalledProcessError as e:
        detail = e.output.decode('utf-8', 'replace') if isinstance(e.output, bytes) else e.output
        print('curl GET error (exit %d): %s' % (e.returncode, detail), file=sys.stderr)
    return None
    
# read the specified URL and output to a file
def geturl(url, token=None, out=None):
    headers = { 'user-agent' : USERAGENT }
    if not token is None:
        headers['Authorization'] = 'Bearer ' + token
    try:
        import ssl
        CTX = ssl.create_default_context()      # verifies the server certificate
        CTX.minimum_version = ssl.TLSVersion.TLSv1_2
        if sys.version_info.major == 2:
            import urllib2
            try:
                fh = urllib2.urlopen(urllib2.Request(url, headers=headers), context=CTX)
                if out is None:
                    return fh.read()
                else:
                    shutil.copyfileobj(fh, out)
            except urllib2.HTTPError as e:
                print('TLSv1_2 sys 2 : HTTP GET error code: %d' % e.code, file=sys.stderr)
                return getcURL(url, headers, out)
            except urllib2.URLError as e:
                print('TLSv1_2 sys 2 : Failed to make request: %s, RETRYING' % e.reason, file=sys.stderr)
                return getcURL(url, headers, out)
            return None

        else:
            from urllib.request import urlopen, Request, URLError, HTTPError
            try:
                fh = urlopen(Request(url, headers=headers), context=CTX)
                if out is None:
                    return fh.read().decode('utf-8')
                else:
                    shutil.copyfileobj(fh, out)
            except HTTPError as e:
                print('TLSv1_2 : HTTP GET error code: %d' % e.code, file=sys.stderr)
                return getcURL(url, headers, out)
            except URLError as e:
                print('TLSv1_2 : Failed to make request: %s' % e.reason, file=sys.stderr)
                return getcURL(url, headers, out)
            return None

    except AttributeError:
      return getcURL(url, headers, out)


################################################################################


DESC = "Recursively download the files of a LAADS URL that are missing or differ in size from the listing, into the given folder"


def sync(src, dest, tok):
    '''synchronize src url with dest directory'''
    try:
        import csv
        files = {}
        files['content'] = [ f for f in csv.DictReader(StringIO(geturl('%s.csv' % src, tok)), skipinitialspace=True) ]
    except ImportError:
        import json
        files = json.loads(geturl(src + '.json', tok))
    
    for f in files['content']:
        # filesize 0 marks a directory
        filesize = int(f['size'])
        path = os.path.join(dest, f['name'])
        url = src + '/' + f['name']
        if filesize == 0:                 # size FROM RESPONSE
            try:
                if not os.path.isdir(path):     # a rerun keeps the folders it made
                    print('creating dir:', path)
                    os.mkdir(path)
                sync(src + '/' + f['name'], path, tok)
            except IOError as e:
                print("mkdir `%s': %s" % (e.filename, e.strerror), file=sys.stderr)
                sys.exit(-1)
        else:
            try:
                if not os.path.exists(path) or os.path.getsize(path) != filesize:  # FROM OS vs listing
                    print('\ndownloading: ' , path)
                    part = path + '.part'       # renamed to path only when complete
                    with open(part, 'w+b') as fh:
                        geturl(url, tok, fh)
                    got = os.path.getsize(part)
                    if got != filesize:
                        os.remove(part)
                        print("download of `%s' stopped at %d of %d bytes; run the command again"
                              % (path, got, filesize), file=sys.stderr)
                        sys.exit(-1)
                    os.replace(part, path)
                else:
                    print('skipping: ', path)
            except IOError as e:
                print("open `%s': %s" % (e.filename, e.strerror), file=sys.stderr)
                sys.exit(-1)
    return 0


def _main(argv):
    parser = argparse.ArgumentParser(prog=argv[0], description=DESC)
    parser.add_argument('-s', '--source', dest='source', metavar='URL', help='Recursively download files at URL', required=True)
    parser.add_argument('-d', '--destination', dest='destination', metavar='DIR', help='Store directory structure in DIR', required=True)
    parser.add_argument('-t', '--token', dest='token', metavar='TOK', default=os.environ.get('EARTHDATA_TOKEN'),
                        help='Use app token TOK to authenticate (default: $EARTHDATA_TOKEN)')
    args = parser.parse_args(argv[1:])
    if not args.token:
        parser.error('set EARTHDATA_TOKEN or pass -t TOK')
    if not os.path.exists(args.destination):
        os.makedirs(args.destination)
    return sync(args.source, args.destination, args.token)


if __name__ == '__main__':
    try:
        sys.exit(_main(sys.argv))
    except KeyboardInterrupt:
        sys.exit(-1)
