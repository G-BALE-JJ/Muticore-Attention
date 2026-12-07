"""Check the two-credit LTCM congestion fixture's RESOURCE_INTERVAL trace."""

import sys


def main():
    sends, commits = {}, {}
    for line in sys.stdin:
        if not line.startswith('[RESOURCE_INTERVAL] '):
            continue
        fields = dict(field.split('=', 1) for field in line.split()[1:])
        request = int(fields['request'])
        if fields['resource'] == 'dma_read_transport':
            sends[request] = int(fields['start_tick'])
        elif fields['resource'] == 'dma_read_landing' and fields['ok'] == '1':
            commits[request] = int(fields['done_tick'])

    if len(sends) != 3 or sends.keys() != commits.keys():
        raise SystemExit(f'Expected three matching sends and commits, got {sends} and {commits}')
    third_send = sorted(sends.values())[2]
    first_commit = min(commits.values())
    print(f'Third read issued at {third_send / 1000:.3f} cycles, '
          f'first data commit at {first_commit / 1000:.3f} cycles')
    if third_send < first_commit:
        raise SystemExit('Third read was issued before either credit was released by LTCM')


if __name__ == '__main__':
    main()
