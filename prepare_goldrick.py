import argparse

from loaders.goldrick import prepare_archive


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive')
    parser.add_argument('--output-dir', default='data/goldrick_v2')
    parser.add_argument('--extract', action='store_true')
    args = parser.parse_args()
    print(prepare_archive(args.archive, args.output_dir, extract=args.extract))


if __name__ == '__main__':
    main()
