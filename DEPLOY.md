# Deploying

The app ships as one Docker image. Any host that builds a `Dockerfile` from a
GitHub repository can run it. Check the host's current pricing and memory
limits first: the app loads an embedding model, so very small free instances
may run out of memory.

1. Create an account on the host.
2. Create a new web service from this GitHub repository (Docker runtime).
3. Add these settings as secrets in the host's dashboard, never in the code:
   - `APP_USERS` as `name:password:role,name:password:role` (use new, strong passwords)
   - `JWT_SECRET`: a long random string
   - `ANTHROPIC_API_KEY`: optional, for written answers (paid; set a spend limit)
4. The app listens on the `PORT` variable if the host sets it, otherwise 7860.
5. Open the link, log in with each role and check what each one can see.

Each user is limited to 30 questions an hour.
