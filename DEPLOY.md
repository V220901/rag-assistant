# Deploying on Render (free web service)

The app ships as one Docker image, described by `Dockerfile` and `render.yaml`.
The running app used about 335 MB of memory in a local test on Windows; the free
service has 512 MB. Check Render's current terms before you start.

1. Push this project to a GitHub repository.
2. Create a Render account and connect your GitHub.
3. Choose **New > Blueprint** and select the repository.
4. When asked, enter:
   - `APP_USERS` as `name:password:role,name:password:role`
     (roles: public, hr, admin). Use new, strong passwords.
   - For written answers, one of `GROQ_API_KEY` (free plan) or
     `ANTHROPIC_API_KEY` (paid; set a spend limit). Both are optional.
5. Wait for the build to finish, open the link and log in with each role.

Good to know about the free service:
- It sleeps after about 15 minutes without visitors. The next visit takes about
  a minute, so open the link shortly before showing it to someone.
- It has very little CPU, so answers are slower than on your computer.
- Each user is limited to 30 questions an hour.
