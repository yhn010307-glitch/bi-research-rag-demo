"""python -m src.web_demo --port 8000"""
import argparse


def main():
    parser = argparse.ArgumentParser(description='BI Research 本地求职演示页（启动不调用模型）')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--host', choices=['127.0.0.1', '0.0.0.0'], default='127.0.0.1', help='0.0.0.0仅供容器内部使用；本机默认只监听回环地址')
    args = parser.parse_args()
    import uvicorn
    from .app import create_app
    uvicorn.run(create_app(), host=args.host, port=args.port, workers=1)


if __name__ == '__main__':
    main()
