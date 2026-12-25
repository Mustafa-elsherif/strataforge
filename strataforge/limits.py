from starlette.responses import JSONResponse
class BodyLimit:
    def __init__(self,app,max_bytes):self.app=app;self.max_bytes=max_bytes
    async def __call__(self,scope,receive,send):
        if scope['type']!='http' or scope.get('method') not in {'POST','PUT','PATCH'}:return await self.app(scope,receive,send)
        chunks=[];size=0
        while True:
            msg=await receive()
            if msg['type']=='http.disconnect':return
            if msg['type']!='http.request':continue
            b=msg.get('body',b'');size+=len(b)
            if size>self.max_bytes:return await JSONResponse({'detail':'Request too large'},status_code=413)(scope,receive,send)
            chunks.append(b)
            if not msg.get('more_body',False):break
        data=b''.join(chunks);sent=False
        async def replay():
            nonlocal sent
            if not sent:
                sent=True;return {'type':'http.request','body':data,'more_body':False}
            return await receive()
        return await self.app(scope,replay,send)
