import argparse
from experiment import seed_fixture
p=argparse.ArgumentParser();p.add_argument('out');a=p.parse_args();seed_fixture(a.out)
